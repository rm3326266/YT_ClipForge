import io, json, shutil, tempfile, unittest
from pathlib import Path
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from app import dev_settings as ds, model_manager as mm, transcriber as tr
from app.models import AnalyzeRequest, VideoJob
from app.server import app

class ModelRefreshTests(unittest.TestCase):
    def test_supported_models_and_default(self):
        self.assertEqual(AnalyzeRequest().whisper_model,'hinglish-apex')
        self.assertEqual(ds.DeveloperSettings().model,'hinglish-apex')
        self.assertEqual(AnalyzeRequest(whisper_model='large-v3-turbo').whisper_model,'large-v3-turbo')
        for old in ('tiny','base','small','medium','large-v3'):
            with self.assertRaises(ValidationError): AnalyzeRequest(whisper_model=old)
            with self.assertRaises(ValidationError): ds.DeveloperSettings(model=old)
            self.assertEqual(TestClient(app).post('/api/developer/action',json={'action':'download','model':old}).status_code,422)
            with self.assertRaises(ValueError): tr.cached_model_path(old)
        self.assertEqual(VideoJob(job_id='old',url='',video_id='',title='old',whisper_model='small').whisper_model,'small')
    def test_migrate_preferences_without_reset(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'developer.json'; settings=ds.DeveloperSettings(cpu_threads=1,device='cuda',encoder='intel',speaker_timeout=600).model_dump()
            for old,new in [('medium','hinglish-apex'),('turbo','large-v3-turbo'),('large-v3-turbo','large-v3-turbo')]:
                path.write_text(json.dumps({**settings,'model':old})); migrated=ds.load_settings(path)
                self.assertEqual(migrated.model_dump(),{**settings,'model':new})
    def test_inventory_and_download_repository(self):
        with patch.object(tr,'cached_model_path',return_value='cached'),patch.object(mm.am,'inventory',return_value=[]):
            self.assertEqual([r['model'] for r in mm.inventory()],list(ds.MODELS))
            for name,repo in ds.MODEL_REPOS.items():
                p=Mock(returncode=0);p.poll.return_value=0;p.stdout=io.StringIO('finished\n')
                with patch.object(mm.subprocess,'Popen',return_value=p) as spawn:
                    mm._download(name); self.assertEqual(spawn.call_args.args[0][-2],repo)
                tr.cached_model_path.assert_called_with(name)
        self.assertEqual(ds.MODEL_REPOS['large-v3-turbo'],'mobiuslabsgmbh/faster-whisper-large-v3-turbo')

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright=None

@unittest.skipIf(sync_playwright is None,'Optional browser test')
class ModelRefreshUI(unittest.TestCase):
    def test_source_selection_and_completed_speaker_cleanup(self):
        static=Path(__file__).resolve().parents[1]/'app'/'static'
        html=(static/'index.html').read_text().replace('<script src="/static/app.js?v=434"></script>','').replace('<script src="/static/developer.js?v=434"></script>','').replace('<link rel="stylesheet" href="/static/styles.css?v=434" />','')
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox']);p=browser.new_page(viewport={'width':1380,'height':880});p.set_default_timeout(5000);errors=[];p.on('pageerror',lambda e:errors.append(str(e)));p.set_content(html);p.add_style_tag(content=(static/'styles.css').read_text())
            p.evaluate('''()=>{window.task={status:'idle',stage:'Ready'};window.cfg={model:'hinglish-apex',device:'auto',encoder:'cpu',cpu_threads:4,ram_gib:0,preload_on_start:false,release_after_job:true};window.fetch=async(path)=>({ok:true,json:async()=>path==='/api/system'?{encoders:{libx264:{ok:true,speed:4}},presets:[],content_profiles:{}}:path.startsWith('/api/developer')?{settings:window.cfg,task:window.task,loaded:[],cores:8}:[]});}''')
            p.add_script_tag(content=(static/'app.js').read_text());p.add_script_tag(content=(static/'developer.js').read_text());p.locator('#importWorkspace').wait_for()
            self.assertEqual(p.locator('#whisperModel option').evaluate_all('(els)=>els.map(e=>e.value)'),['hinglish-apex','large-v3-turbo']);self.assertEqual(p.locator('#whisperModel').input_value(),'hinglish-apex')
            p.locator('#whisperModel').select_option('large-v3-turbo');p.evaluate('window.applyDeveloperPreferences()');self.assertEqual(p.evaluate('analysisOptions().whisper_model'),'large-v3-turbo');self.assertEqual(p.locator('#transcriptPanel').count(),0)
            p.evaluate('''()=>{window.j={job_id:'abcd1234',pipeline:'ai_first',status:'ready',progress:100,title:'Talk',duration:60,message:'Review clips',clips:[],speaker:{status:'running',stage:'embeddings',percent:80,started_at:1}};renderJob(j);}''');p.locator('#speakerPanel').wait_for();self.assertTrue(p.locator('#overallTrack').is_hidden())
            p.evaluate('''()=>{j.speaker={status:'done',stage:'Speaker identification complete',percent:100,speakers:2,finished_at:5};renderJob(j);}''');p.locator('#speakerPanel').wait_for(state='hidden');self.assertIn('2 speakers',p.locator('#taskToast').inner_text());self.assertTrue(p.locator('#overallTrack').is_hidden());self.assertEqual(p.evaluate('state.currentJob.speaker.speakers'),2)
            p.evaluate("window.task={status:'running',stage:'Downloading large-v3',action:'download',model:'hinglish-apex',started_at:Date.now()/1000,percent:null}");p.locator('#modelTaskPanel').wait_for();self.assertTrue(p.locator('#speakerPanel').is_hidden());self.assertTrue(p.locator('#overallTrack').is_visible())
            p.evaluate("window.task={status:'done',stage:'Download complete',action:'download',percent:100}");p.locator('#modelTaskPanel').wait_for(state='hidden');self.assertTrue(p.locator('#overallTrack').is_hidden());self.assertEqual(errors,[]);browser.close()
