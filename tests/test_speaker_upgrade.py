import json, os, tempfile, threading, time, unittest
from pathlib import Path
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from app import advanced_models as am, diarization as dia, job_manager as jm
from app.dev_settings import DeveloperSettings
from app.intelligence import DEFAULT_PROMPT, discover
from app.models import AnalyzeRequest, VideoJob
from app.server import app
from app.editor import RenderCancelled

CAPS=[{'start':0,'end':10,'text':'First idea'},{'start':10,'end':24,'text':'Complete story'}]

class SpeakerUpgrade(unittest.TestCase):
    def test_cuda_install_uses_shared_pytorch_and_probe(self):
        with tempfile.TemporaryDirectory() as d,patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_probe',side_effect=[False,False,True]):
            run=Mock();am.install_speaker(run,Mock(),cuda=True)
            commands=[x.args[0] for x in run.call_args_list]
            self.assertTrue(any('https://download.pytorch.org/whl/cu128' in c for c in commands))
            self.assertTrue(all(c[0]==str(am.speaker_python()) for c in commands[1:]))
            self.assertIn('torch.cuda.is_available()',commands[-1][-1]);self.assertEqual(json.loads(am.speaker_runtime_marker().read_text())['variant'],'cuda')
    def test_auto_device_uses_cuda_and_forced_mode_fails(self):
        import types,sys
        torch=Mock();torch.cuda.is_available.return_value=True;torch.cuda.get_device_name.return_value='RTX 3050';torch.device.side_effect=lambda x:x
        pipeline=Mock();audio=types.ModuleType('pyannote.audio');audio.Pipeline=Mock();audio.Pipeline.from_pretrained.return_value=pipeline
        with patch.dict(sys.modules,{'torch':torch,'pyannote':types.ModuleType('pyannote'),'pyannote.audio':audio}),patch.dict(os.environ,{'CLIPFORGE_SPEAKER_DEVICE':'auto'}):
            dia._load('local');pipeline.to.assert_called_with('cuda');self.assertIn('RTX 3050',pipeline._clipforge_device)
            torch.cuda.is_available.return_value=False;dia._load('local');pipeline.to.assert_called_with('cpu')
            with patch.dict(os.environ,{'CLIPFORGE_SPEAKER_DEVICE':'cuda'}):
                with self.assertRaisesRegex(RuntimeError,'CUDA probe failed'):dia._load('local')
    def test_cache_hit_and_speaker_count_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'video';source.write_bytes(b'abc');model=root/'model';model.mkdir();(model/'config.yaml').write_text('x');cache=root/'speaker-cache';cache.mkdir()
            key=dia.cache_key(source,24,model,2);(cache/f'{key}.json').write_text(json.dumps([[0,10,'A']]))
            self.assertNotEqual(key,dia.cache_key(source,24,model,3))
            with patch('app.advanced_models.speaker_path',return_value=str(model)),patch('app.config.DATA_DIR',root),patch('app.dev_settings.settings',return_value=DeveloperSettings()),patch.object(dia,'preload') as preload:
                progress=Mock();self.assertEqual(dia.diarize(source,24,progress=progress,num_speakers=2),[[0,10,'A']]);preload.assert_not_called();self.assertEqual(progress.call_args.args[0]['device'],'Cache')
    def test_no_progress_timeout(self):
        with tempfile.TemporaryDirectory() as d,patch.object(dia,'_PROCESS',Mock(poll=lambda:None)),patch.object(dia.time,'monotonic',side_effect=[0,301]):
            with self.assertRaisesRegex(TimeoutError,'no progress'):dia._wait_file(Path(d)/'missing',lambda:None,300)
    def test_progress_published_before_worker_and_skip_preserves_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'video';path.write_bytes(b'x');jid='abcd1234'
            job=VideoJob(job_id=jid,url='',video_id='',title='Talk',authorized=True,status='analyzing',speaker={'status':'pending'})
            info=dict(video_path=path,duration=24,title='Talk',video_id='x',channel='',thumbnail='',heatmap=[],captions=CAPS)
            def inference(path,duration,check,*,progress,num_speakers):
                self.assertEqual(job.status,'ready');self.assertEqual(jm.store().transcript(jid),CAPS);self.assertTrue(job.clips);self.assertEqual(num_speakers,2)
                progress({'stage':'segmentation','device':'NVIDIA CUDA · RTX','completed':0,'total':10});self.assertEqual(job.speaker['percent'],0)
                progress({'stage':'segmentation','device':'NVIDIA CUDA · RTX','completed':5,'total':10});self.assertEqual(job.speaker['percent'],50)
                self.assertEqual(TestClient(app).post(f'/api/jobs/{jid}/speakers/skip').status_code,200)
                check()
            with patch.object(jm,'JOBS_DIR',root/'jobs'),patch.object(jm,'_JOBS',{jid:job}),patch.object(jm,'_CANCEL',{jid:threading.Event()}),patch.object(jm,'_SPEAKER_CANCEL',{}),patch.object(jm,'local_video_info',return_value=info),patch.object(jm,'compute_audio_energy_curve',return_value=[.2]*24),patch.object(jm,'diarize',side_effect=inference),patch.object(jm,'release_models'),patch.object(am,'release_ollama'):
                jm._run_analysis_worker(jid,AnalyzeRequest(authorized=True,use_whisper=False,use_semantic=False,speaker_diarization=True,num_speakers=2,min_duration=8,max_duration=24),path,'Talk')
                self.assertEqual(job.status,'ready');self.assertEqual(job.speaker['status'],'skipped');self.assertEqual(jm.store().transcript(jid),CAPS)
    def test_default_prompt_applies_to_blank(self):
        ask=Mock(return_value={'clips':[]});discover(CAPS,24,'Talk','model','   ',8,24,ask=ask);self.assertIn(DEFAULT_PROMPT,ask.call_args.args[1])
    def test_restart_recovery_keeps_ready_job(self):
        with tempfile.TemporaryDirectory() as d,patch.object(jm,'JOBS_DIR',Path(d)/'jobs'),patch.object(jm,'_JOBS',{}):
            job=VideoJob(job_id='abcd1234',url='',video_id='',title='Talk',status='ready',speaker={'status':'running'});jm._save_job(job)
            recovered=jm.get_job(job.job_id);self.assertEqual(recovered.status,'ready');self.assertEqual(recovered.speaker['status'],'interrupted')

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright=None

@unittest.skipIf(sync_playwright is None,'Optional browser test')
class SpeakerUpgradeUI(unittest.TestCase):
    def test_independent_speaker_panel_and_optional_prompt(self):
        import shutil
        static=Path(__file__).resolve().parents[1]/'app'/'static'
        html=(static/'index.html').read_text().replace('<script src="/static/app.js?v=425"></script>','').replace('<script src="/static/developer.js?v=425"></script>','').replace('<link rel="stylesheet" href="/static/styles.css?v=425" />','')
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1380,'height':880});page.set_default_timeout(5000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html);page.add_style_tag(content=(static/'styles.css').read_text())
            page.evaluate('''()=>{window.job={job_id:'abcd1234',title:'Talk',status:'ready',progress:100,message:'Review clips',warnings:[],duration:24,video_stream_url:'/api/jobs/abcd1234/video',clips:[{id:'c',index:1,start:0,end:24,duration:24,score:90,status:'accepted',signals:[],render_status:'idle',title_idea:'Talk',hook_text:'Hook',transcript_preview:'A story'}],speaker:{status:'running',stage:'segmentation',device:'NVIDIA CUDA · RTX 3050',completed:5,total:10,percent:50,speed:2,started_at:Date.now()/1000,updated_at:Date.now()/1000,eta_seconds:3}};window.fetch=async(path,opts={})=>{let data=window.job;if(path==='/api/system')data={encoders:{libx264:{ok:true,speed:4}},presets:[{key:'none',label:'Raw'}],content_profiles:{}};else if(path==='/api/jobs')data=[window.job];else if(path.endsWith('/speakers/skip')){window.job.speaker={status:'skipped',stage:'Speaker identification skipped'};data=window.job;}else if(path==='/api/projects'||path==='/api/library')data=[];return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};};}''')
            page.add_script_tag(content=(static/'app.js').read_text());page.locator('#speakerPanel').wait_for();page.locator('.clip-card').wait_for()
            self.assertIn('RTX 3050',page.locator('#speakerDevice').inner_text());self.assertEqual(page.locator('#speakerPercent').inner_text(),'50%');self.assertTrue(page.locator('#renderBtn').is_disabled());self.assertTrue(page.locator('.start-input').is_enabled());self.assertTrue(page.locator('#customPromptField').is_hidden())
            page.locator('#skipSpeaker').click();page.locator('#speakerPanel').wait_for(state='hidden');self.assertIn('skipped',page.locator('#taskToast').inner_text());self.assertTrue(page.locator('#renderBtn').is_enabled());page.locator('#advancedImport summary').click();page.locator('#customPromptEnabled').check();page.locator('#analysisPrompt').fill('Find funny moments');self.assertEqual(page.evaluate('analysisOptions().analysis_prompt'),'Find funny moments');page.locator('#resetPrompt').click();self.assertEqual(page.evaluate('analysisOptions().analysis_prompt'),'');self.assertEqual(errors,[]);browser.close()
