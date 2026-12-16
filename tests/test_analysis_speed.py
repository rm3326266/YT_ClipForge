import tempfile, time, unittest, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from app import job_manager as jm, transcriber as tr
from app.audio_energy import compute_audio_energy_curve
from app.config import get_ffmpeg_exe
from app.models import AnalyzeRequest, VideoJob, WordTiming

class AnalysisSpeedTests(unittest.TestCase):
    def test_audio_stream_real_and_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tone.wav'
            subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','sine=frequency=440:duration=12','-ac','1','-ar','8000',str(p)],check=True)
            events=[]; result=compute_audio_energy_curve(p,12,progress=lambda a,b:events.append((a,b)))
            self.assertEqual(len(result),12);self.assertEqual(events[0],(0,12));self.assertEqual(events[-1],(12,12))
            def cancel(): raise jm.RenderCancelled('test')
            with self.assertRaises(jm.RenderCancelled):compute_audio_energy_curve(p,12,check_cancel=cancel)
    def test_cuda_runtime_probe(self):
        fake=SimpleNamespace(get_cuda_device_count=lambda:0,get_supported_compute_types=lambda x:{'int8_float16'})
        with patch.dict(sys.modules,{'ctranslate2':fake}):self.assertFalse(tr.cuda_status()[0])
        fake.get_cuda_device_count=lambda:1
        with patch.dict(sys.modules,{'ctranslate2':fake}):self.assertTrue(tr.cuda_status()[0])
    def test_cuda_inference_failure_cpu_retry_fast_beam(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'media';p.write_bytes(b'test');gpu=Mock();cpu=Mock();gpu.transcribe.side_effect=RuntimeError('CUDA DLL missing')
            cpu.transcribe.return_value=([SimpleNamespace(text='hello',end=.8,words=[SimpleNamespace(word='hello',start=.1,end=.5)])],None)
            events=[]
            with patch.object(tr,'DATA_DIR',Path(d)),patch.object(tr,'_extract_wav_slice'),patch.object(tr,'_get_whisper_model',side_effect=[(gpu,'cuda'),(cpu,'cpu')]),patch.object(tr,'_CUDA_WORKS',True),patch.object(tr,'_CUDA_REASON',''):
                text,words=tr.transcribe_clip_range(p,2,3,'large-v3-turbo',fast=True,progress=lambda *v:events.append(v))
                self.assertFalse(tr._CUDA_WORKS)
            self.assertEqual(text,'hello');self.assertEqual(words[0].start,2.1);self.assertEqual(cpu.transcribe.call_args.kwargs['beam_size'],1)
            self.assertTrue(any('CUDA DLL missing' in e[2] for e in events));self.assertEqual(events[-1][:2],(1,1))
    def test_range_merge_and_progress(self):
        self.assertEqual(jm.merge_ranges([(3,9),(0,4),(12,14)]),[(0,9),(12,14)])
        events=[]
        def fake(path,a,b,model,**kw):
            kw['progress'](b-a,b-a,'CPU INT8');return 'hi',[WordTiming(word='hi',start=a,end=a+.1)]
        with patch.object(tr,'transcribe_clip_range',side_effect=fake):
            segs=tr.transcribe_ranges(Path('fake'),[(10,110),(200,210)],'large-v3-turbo',fast=True,progress=lambda *x:events.append(x))
        self.assertEqual([s['start'] for s in segs],[10,100,200]);self.assertEqual(events[-1],(110,110,'CPU INT8'))
    def test_fast_shortlist_vs_full(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); media=root/'media';media.write_bytes(b'fake'); energy=[.2]*3600
            for k in (50,400,1000,2000):energy[k:k+25]=[.95]*25
            for mode in ('fast','full'):
                job=VideoJob(job_id='aabbccdd',url='',video_id='',title='test',analysis_mode=mode)
                req=AnalyzeRequest(authorized=True,max_clips=6,analysis_mode=mode,use_semantic=False)
                seen=[]
                def asr(path,ranges,model,**kw):
                    seen.extend(ranges);total=sum(b-a for a,b in ranges);kw['progress'](total,total,'CPU INT8');return []
                info=dict(video_path=media,duration=3600,title='test',video_id='test',channel='',thumbnail='',heatmap=[],captions=[])
                with patch.object(jm,'JOBS_DIR',root/'jobs'),patch.object(jm,'_JOBS',{job.job_id:job}),patch.object(jm,'_CANCEL',{job.job_id:__import__('threading').Event()}),patch.object(jm,'local_video_info',return_value=info),patch.object(jm,'compute_audio_energy_curve',return_value=energy),patch.object(jm,'is_whisper_available',return_value=True),patch.object(jm,'transcribe_ranges',side_effect=asr):
                    jm._run_analysis_worker(job.job_id,req,media,'test')
                self.assertEqual(job.status,'ready',job.error);self.assertEqual(job.analysis['stage'],'Analysis complete');self.assertEqual(job.asr_device,'CPU INT8')
                if mode=='fast':
                    self.assertLess(sum(b-a for a,b in seen),600);self.assertFalse(job.full_transcript_ready)
                    self.assertTrue(all(any(a<=c.start and c.end<=b for a,b in seen) for c in job.clips))
                else:self.assertEqual(seen,[(0.,3600.)]);self.assertTrue(job.full_transcript_ready)
