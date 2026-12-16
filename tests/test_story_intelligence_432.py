import json, tempfile, unittest, subprocess, base64
from pathlib import Path
from unittest.mock import patch, Mock
from app import ai_first, transcript_quality as tq, visual_review as vr
from app.story_intelligence import sid, ref, partition, reliability
from app.intelligence import segments_for
from app.models import AnalyzeRequest, WordTiming
from app.config import get_ffmpeg_exe


def rows(n=12):
    return [{'start':i*5,'end':(i+1)*5,'text':f'This is a complete useful explanation about example number {i}.'} for i in range(n)]


def proposal(a,b,title='Story',score=95):
    return {'first_id':sid(a),'last_id':sid(b),'score':score,'title':title,'reason':'A complete explanation'}


def review(**kw):
    return {'review':dict(hook=80,context=90,completeness=90,payoff=80,value=90,standalone=True,exclude=False,reason='Clear context and conclusion',**kw)}


class StoryTests(unittest.TestCase):
    def run_ai(self,caps,ask,**kw):
        with tempfile.TemporaryDirectory() as d,patch.object(ai_first,'device_info',return_value='mock'):
            return ai_first.analyze(caps,caps[-1]['end'],'Story test','qwen','',8,120,ask=ask,cache_dir=d,**kw)

    def test_story_map_reconciliation_ads_and_independent_review(self):
        caps=rows(); calls=[]
        def ask(model,prompt,check,telemetry):
            data=json.loads(prompt.rsplit('\n',1)[-1]);calls.append(prompt)
            if 'Classify the video' in prompt:return {'category':'Comedy','format':'Animated storytelling'}
            if 'Identify natural topic' in prompt:return {'topics':[proposal(0,3,'Bhoot')|{'kind':'explanation'},proposal(4,5,'Sponsor')|{'kind':'ad'},proposal(6,11,'Pret')|{'kind':'explanation'}]}
            if 'Reconcile adjacent' in prompt:return {'topics':data}
            if 'Independently review' in prompt:return review()
            a,b=ref(data[0]['id']),ref(data[-1]['id']);return {'clips':[proposal(a,b)]}
        r=self.run_ai(caps,ask)
        self.assertEqual([t['title'] for t in r['topics']],['Bhoot','Sponsor','Pret']);self.assertEqual(len(r['clips']),2)
        self.assertEqual({(c.start,c.end) for c in r['clips']},{(0,20),(30,60)})
        self.assertTrue(all(c.score!=95 for c in r['clips']));self.assertEqual(r['profile']['format'],'Animated storytelling')
        self.assertEqual(sum('Independently review' in p for p in calls),2)

    def test_invalid_ids_and_duration_recovery(self):
        caps=rows()
        def ask(model,prompt,check,telemetry):
            if 'Classify the video' in prompt:return {'category':'Talk'}
            if 'Identify natural topic' in prompt:return {'topics':[proposal(0,11,'Story')]}
            if 'Repair these rejected' in prompt:return {'clips':[proposal(0,3),proposal(5,8)]}
            if 'Independently review' in prompt:return review()
            return {'clips':[{'first_id':35,'last_id':50,'score':99,'title':'Confused time'},proposal(0,0)]}
        r=self.run_ai(caps,ask)
        self.assertEqual(len(r['clips']),2);self.assertEqual([p['validation'] for p in r['proposals'][:2]],['invalid IDs','valid before merge/ranking'])
        self.assertIn('context_expansion',r['proposals'][1]);self.assertTrue(all(p['origin']=='recovery' and p['recovery_of'] for p in r['proposals'][2:]))

    def test_reliability_cap_and_quality_rejection(self):
        caps=rows();caps[0]['text']='echo '*30;caps[1]['text']='echo '*30
        def ask(model,prompt,check,telemetry):
            if 'Classify the video' in prompt:return {'category':'Talk'}
            if 'Identify natural topic' in prompt:return {'topics':[proposal(0,11)]}
            if 'Independently review' in prompt:
                data=json.loads(prompt.rsplit('\n',1)[-1]);r=review();r['review']['exclude']=ref(data[0]['id'])==6;return r
            return {'clips':[proposal(0,3),proposal(6,9)]}
        r=self.run_ai(caps,ask);self.assertEqual(len(r['clips']),1);self.assertLessEqual(r['clips'][0].score,59);self.assertIn('transcript needs review',r['clips'][0].quality_review['status']);self.assertEqual(r['proposals'][1]['validation'],'rejected by quality review')

    def test_dedup_keeps_distinct_nested_clips_and_failed_review(self):
        def ask(model,prompt,check,telemetry):
            if 'Classify the video' in prompt:return {'category':'Talk'}
            if 'Identify natural topic' in prompt:return {'topics':[proposal(0,11)]}
            if 'Independently review' in prompt:raise TimeoutError()
            return {'clips':[proposal(0,9),proposal(0,8),proposal(2,4)]}
        r=self.run_ai(rows(),ask);self.assertEqual(len(r['clips']),2);self.assertEqual(r['failed_batches'],3);self.assertTrue(all(c.score<=50 for c in r['clips']));self.assertTrue(any(p['validation']=='deduplicated after review' for p in r['proposals']))

    def test_review_refines_missing_context_with_second_evaluation(self):
        def ask(model,prompt,check,telemetry):
            if 'Classify the video' in prompt:return {'category':'Talk'}
            if 'Identify natural topic' in prompt:return {'topics':[proposal(0,11)]}
            if 'Independently review' in prompt:
                data=json.loads(prompt.rsplit('\n',1)[-1]);r=review()
                if ref(data[0]['id'])==2:r['review'].update(standalone=False,context=20,refined_first_id=sid(0),refined_last_id=sid(5))
                return r
            return {'clips':[proposal(2,5)]}
        r=self.run_ai(rows(),ask);self.assertEqual(len(r['clips']),1);self.assertEqual((r['clips'][0].start,r['clips'][0].end),(0,30));self.assertTrue(r['proposals'][0]['boundary_refinement']['accepted'])

    def test_default_duration_limits_and_explicit_override(self):
        self.assertEqual((AnalyzeRequest(pipeline='ai_first').min_duration,AnalyzeRequest(pipeline='ai_first').max_duration),(8,120))
        self.assertEqual(AnalyzeRequest(pipeline='ai_first',max_duration=56).max_duration,56)
        self.assertEqual(AnalyzeRequest().max_duration,56)


class RecoveryTests(unittest.TestCase):
    def test_detect_repeated_sparse_confidence_and_recover_only_bad(self):
        caps=rows(3);caps[1]['text']='echo '*40
        self.assertEqual(len(tq.assess(caps)),1)
        def decode(path,a,b,model,**kw):
            self.assertEqual((a,b),(2.5,12.5));self.assertTrue(kw['recovery']);return '',[WordTiming(word=w,start=5+i*.5,end=5+(i+1)*.5) for i,w in enumerate('A clear complete recovered sentence with useful context.'.split())]
        with patch.object(tq.tr,'cached_model_path',side_effect=RuntimeError):
            fixed,report=tq.recover(Path('unused'),caps,15,'hinglish-apex',decode=decode)
        self.assertEqual(fixed[0],caps[0]);self.assertEqual(fixed[-1],caps[-1]);self.assertEqual(report['attempts'][0]['result'],'recovered');self.assertFalse(report['remaining'])

    def test_failed_primary_optional_fallback_and_no_silent_loss(self):
        caps=rows(3);caps[1]['text']=('echo '*30).strip();seen=[]
        def decode(path,a,b,model,**kw):
            seen.append(model);return '',[]
        with patch.object(tq.tr,'cached_model_path',return_value='local'):
            fixed,report=tq.recover(Path('unused'),caps,15,'hinglish-apex',decode=decode)
        self.assertEqual(seen,['hinglish-apex','large-v3-turbo']);self.assertEqual(fixed,caps);self.assertEqual(len(report['remaining']),1)

    def test_vad_gap_silence_vs_speech_and_cancel(self):
        caps=[rows(3)[0],rows(3)[2]];calls=[]
        def decode(path,a,b,model,**kw):calls.append((a,b));return '',[]
        with patch.object(tq.tr,'cached_model_path',side_effect=RuntimeError):
            _,report=tq.recover(Path('unused'),caps,15,'hinglish-apex',gap_probe=lambda *a:False,decode=decode);self.assertFalse(calls);self.assertFalse(report['remaining'])
            _,report=tq.recover(Path('unused'),caps,15,'hinglish-apex',gap_probe=lambda *a:True,decode=decode);self.assertEqual(calls,[(2.5,12.5)]);self.assertIn('unrecovered speech gap',report['remaining'][0]['flags'])
        with self.assertRaises(KeyboardInterrupt):tq.recover(Path('unused'),caps,15,'hinglish-apex',check=lambda:(_ for _ in ()).throw(KeyboardInterrupt()))


class VisionTests(unittest.TestCase):
    def test_optional_vision_local_frames_cache_and_unload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.mp4';p.write_bytes(b'media');cache=Path(d)/'cache';ask=Mock(return_value={'observations':'visible topic card'});extract=Mock(return_value='jpeg')
            with patch.object(vr.am,'ollama_tags',return_value=[{'name':'vision:local','digest':'hash'}]),patch.object(vr.am,'request',return_value={'capabilities':['vision']}),patch.object(vr.am,'release_ollama') as release:
                args=(p,'qwen','vision:local',[(0,1,0,10)])
                result=vr.review_candidates(*args,ask=ask,extract=extract,cache_dir=cache)
                self.assertEqual(result[(0,1)],'visible topic card');self.assertEqual(extract.call_count,3);self.assertEqual(ask.call_args.kwargs['images'],['jpeg']*3)
                self.assertEqual([x.args[0] for x in release.call_args_list],['qwen','vision:local'])
                self.assertEqual(vr.review_candidates(*args,ask=ask,extract=extract,cache_dir=cache),result);self.assertEqual(ask.call_count,1)
            with patch.object(vr.am,'ollama_tags',return_value=[]):self.assertEqual(vr.review_candidates(*args,ask=ask,extract=extract,cache_dir=cache),{})

    def test_real_frame_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'video.mp4'
            subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','color=c=blue:s=320x180:d=1','-c:v','libx264','-threads','1',str(p)],check=True,timeout=15)
            frame=base64.b64decode(vr.extract_frame(p,.5,lambda:None));self.assertEqual(frame[:2],b'\xff\xd8');self.assertGreater(len(frame),100)
