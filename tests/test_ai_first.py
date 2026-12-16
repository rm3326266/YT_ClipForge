import json, tempfile, threading, unittest, wave
from pathlib import Path
from unittest.mock import patch, Mock
from app import ai_first, job_manager as jm, diarization as dia
from app.story_intelligence import sid, ref
from app.models import AnalyzeRequest, VideoJob, ClipCandidate, ClipStatus
from app.dev_settings import DeveloperSettings


def transcript(n=10):
    return [{'start':i*10,'end':(i+1)*10,'text':f'Story {i} with setup and payoff.'} for i in range(n)]


class AIFirstTests(unittest.TestCase):
    def test_mandatory_full_transcription_and_no_auto_speakers(self):
        r=AnalyzeRequest(pipeline='ai_first',use_whisper=False,analysis_mode='fast',speaker_diarization=True,ai_discovery=False,content_type='gaming')
        self.assertTrue(r.use_whisper and r.ai_discovery);self.assertEqual(r.analysis_mode,'full');self.assertFalse(r.speaker_diarization);self.assertEqual(r.content_type,'auto')

    def test_ai_only_worker_and_transcript_persisted(self):
        caps=transcript(4); jid='aabbccdd'
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/'source.mp4';path.write_bytes(b'test')
            job=VideoJob(job_id=jid,pipeline='ai_first',url='',video_id='',title='Talk',status='analyzing',authorized=True)
            info=dict(video_path=path,duration=40,title='Talk',video_id='x',channel='',thumbnail='',heatmap=[(0,1,1)],captions=[])
            def analyze(*a,**kw):
                self.assertEqual(jm.store().transcript(jid),caps)
                kw['progress']('Mapping topics',1,1,'Ollama',{'tokens_per_second':10})
                return {'category':'Podcast','topics':[{'title':'Story','start':0,'end':40}],'clips':[ClipCandidate(id='clip_a',index=1,start=0,end=30,duration=30,score=90)],'failed_batches':0}
            with patch.object(jm,'JOBS_DIR',root/'jobs'),patch.object(jm,'_JOBS',{jid:job}),patch.object(jm,'_CANCEL',{jid:threading.Event()}),patch.object(jm,'_SPEAKER_CANCEL',{}),patch.object(jm,'local_video_info',return_value=info),patch.object(jm,'compute_audio_energy_curve') as energy,patch.object(jm,'generate_candidate_clips') as heuristic,patch.object(jm,'is_whisper_available',return_value=True),patch.object(jm,'transcribe_ranges',return_value=caps) as asr,patch.object(jm.am,'ollama_model',return_value='qwen'),patch.object(jm.am,'release_ollama'),patch.object(jm.dia,'release'),patch.object(jm,'release_models'),patch.object(jm.model_manager,'release_all'),patch.object(ai_first,'analyze',side_effect=analyze),patch.object(jm,'diarize') as speakers:
                jm._run_analysis_worker(jid,AnalyzeRequest(pipeline='ai_first',authorized=True),path,'Talk')
                self.assertEqual(job.status,'ready');self.assertEqual(job.ai_category,'Podcast');self.assertTrue(job.full_transcript_ready);self.assertFalse(job.has_heatmap);self.assertEqual(asr.call_args.args[1],[(0.,40)])
                energy.assert_not_called();heuristic.assert_not_called();speakers.assert_not_called()
                with self.assertRaisesRegex(ValueError,'Accept'): jm.start_speaker(jid)

    def test_no_fixed_candidate_limit_and_cached_batches(self):
        caps=transcript(90); calls=[]
        def ask(model,prompt,check,report):
            calls.append(prompt); rows=json.loads(prompt.rsplit('\n',1)[-1])
            if 'Classify the video' in prompt: return {'category':'Talk'}
            if 'Reconcile adjacent' in prompt:return {'topics':[{'first_id':rows[0]['first_id'],'last_id':rows[-1]['last_id'],'title':'Talk'}]}
            ids=[r['id'] for r in rows]
            if 'Identify natural topic' in prompt:return {'topics':[{'first_id':ids[0],'last_id':ids[-1],'title':'Talk'}]}
            if 'Independently review' in prompt:return {'review':dict(hook=85,context=90,completeness=90,payoff=90,value=90,standalone=True,exclude=False)}
            if 'Repair these rejected' in prompt:return {'clips':[]}
            return {'clips':[{'first_id':i,'last_id':sid(ref(i)+1),'score':90,'title':f'Story {i}'} for i in ids[:-1] if ref(i)%2==0]+[{'first_id':-1,'last_id':999,'score':99}]}
        with tempfile.TemporaryDirectory() as d,patch.object(ai_first,'device_info',return_value='RTX'):
            r=ai_first.analyze(caps,900,'Talk','qwen','',18,56,ask=ask,cache_dir=d)
            self.assertGreater(len(r['clips']),25);self.assertTrue(all(c.end<=900 for c in r['clips']));self.assertEqual(r['failed_batches'],0);self.assertEqual(len(r['topics']),1)
            n=len(calls);r2=ai_first.analyze(caps,900,'Talk','qwen','',18,56,ask=ask,cache_dir=d);self.assertGreater(len(calls),n);self.assertEqual(len(r2['clips']),len(r['clips']))

    def test_failed_batches_keep_successful_candidates(self):
        caps=transcript(90); warns=[]
        def ask(model,prompt,check,report):
            rows=json.loads(prompt.rsplit('\n',1)[-1])
            if 'Classify the video' in prompt:return {'category':'Talk'}
            if 'Reconcile adjacent' in prompt:return {'topics':[{'first_id':rows[0]['first_id'],'last_id':rows[-1]['last_id'],'title':'Talk'}]}
            a,b=rows[0]['id'],rows[-1]['id']
            if 'Identify natural topic' in prompt:return {'topics':[{'first_id':a,'last_id':b,'title':'Talk'}]}
            if 'Independently review' in prompt:return {'review':dict(hook=85,context=90,completeness=90,payoff=90,value=90,standalone=True,exclude=False)}
            if ref(a)==0:raise TimeoutError()
            return {'clips':[{'first_id':a,'last_id':sid(min(ref(a)+2,ref(b))),'score':80}]}
        with tempfile.TemporaryDirectory() as d,patch.object(ai_first,'device_info',return_value='RTX'):
            r=ai_first.analyze(caps,900,'Talk','qwen','',18,56,ask=ask,cache_dir=d,warn=warns.append)
            self.assertGreater(r['failed_batches'],0);self.assertTrue(r['clips']);self.assertTrue(any('retrying' in w for w in warns))

    def test_selected_audio_remapping_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'video';path.write_bytes(b'v');model=root/'model';model.mkdir();(model/'config.yaml').write_text('x')
            def extract(path,a,b,out,check_cancel):
                with wave.open(str(out),'wb') as f:
                    f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(b'\0'*(int((b-a)*16000)*2))
            def wait(output,check,timeout,metrics,progress):
                output.write_text(json.dumps([[0,2,'A'],[3,5,'A'],[2,3,'B']]))
            proc=Mock()
            with patch('app.advanced_models.speaker_path',return_value=str(model)),patch('app.config.DATA_DIR',root),patch('app.dev_settings.settings',return_value=DeveloperSettings()),patch('app.transcriber._extract_wav_slice',side_effect=extract) as extract_mock,patch.object(dia,'preload',return_value='NVIDIA CUDA'),patch.object(dia,'_PROCESS',proc),patch.object(dia,'_wait_file',side_effect=wait):
                turns=dia.diarize(path,100,ranges=[(10,12),(40,42)])
                self.assertEqual(turns,[(10,12,'A'),(40,42,'A')]);self.assertEqual(extract_mock.call_count,2)
                self.assertEqual(dia.diarize(path,100,ranges=[(10,12),(40,42)]),[[10,12,'A'],[40,42,'A']]);self.assertEqual(extract_mock.call_count,2)

if __name__=='__main__':unittest.main()

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright=None

@unittest.skipIf(sync_playwright is None,'Optional browser test')
class AIFirstUI(unittest.TestCase):
    def test_stage_based_workspace(self):
        import shutil
        static=Path(__file__).resolve().parents[1]/'app'/'static'
        html=(static/'index.html').read_text().replace('<script src="/static/app.js?v=434"></script>','').replace('<script src="/static/developer.js?v=434"></script>','').replace('<link rel="stylesheet" href="/static/styles.css?v=434" />','')
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1380,'height':880});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.set_content(html);page.add_style_tag(content=(static/'styles.css').read_text())
            page.evaluate('''()=>{window.fetch=async(path)=>({ok:true,json:async()=>path==='/api/system'?{encoders:{libx264:{ok:true,speed:4}},presets:[{key:'none',label:'Raw'}],content_profiles:{}}:[]});}''')
            page.add_script_tag(content=(static/'app.js').read_text());page.locator('#importWorkspace').wait_for();self.assertTrue(page.locator('#maxClips').is_hidden());self.assertEqual(page.locator('#whisper').count(),0);self.assertEqual(page.locator('#whisperModel').input_value(),'hinglish-apex');self.assertTrue(page.locator('.editor-sidebar').is_hidden());self.assertEqual(page.evaluate('analysisOptions().pipeline'),'ai_first')
            page.evaluate('''()=>{window.testJob={pipeline:'ai_first',job_id:'abcd1234',title:'Talk',status:'analyzing',progress:82,message:'Mapping topics',warnings:[],duration:120,video_stream_url:'/api/jobs/abcd1234/video',clips:[],speaker:{},topics:[]};renderJob(testJob);}''')
            self.assertTrue(page.locator('#importWorkspace').is_hidden());self.assertTrue(page.locator('#processingSteps').is_visible())
            page.evaluate('''()=>{Object.assign(testJob,{status:'ready',progress:100,ai_category:'Podcast',topics:[{title:'Story',start:0,end:40}],clips:[{id:'c1',index:1,start:0,end:30,duration:30,score:90,status:'accepted',signals:[],render_status:'idle',title_idea:'Story',hook_text:'Hook',transcript_preview:'Story'},{id:'c2',index:2,start:40,end:70,duration:30,score:80,status:'pending',signals:[],render_status:'idle',title_idea:'Second story',hook_text:'Hook',transcript_preview:'Story'}]});renderJob(testJob);}''')
            self.assertTrue(page.locator('#topicPanel').is_visible());self.assertTrue(page.locator('.editor-sidebar').is_hidden());self.assertEqual(page.locator('.clip-card').count(),2);page.locator('#finalizeClips').click();self.assertTrue(page.locator('.editor-sidebar').is_visible());self.assertTrue(page.locator('#finalSpeakers').is_enabled());self.assertEqual(page.locator('.clip-card').count(),1)
            page.locator('#backReview').click();self.assertTrue(page.locator('.editor-sidebar').is_hidden());self.assertEqual(page.locator('.clip-card').count(),2);page.locator('#newProject').click();self.assertTrue(page.locator('#importWorkspace').is_visible());self.assertEqual(errors,[]);browser.close()
