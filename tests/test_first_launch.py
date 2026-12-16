import tempfile, unittest, shutil, json
from pathlib import Path
from unittest.mock import patch, Mock
from contextlib import ExitStack
from fastapi.testclient import TestClient
from app import first_launch as fl, model_manager as mm, advanced_models as am
from app.server import app, STATIC_DIR
try: from playwright.sync_api import sync_playwright
except ImportError: sync_playwright=None

class FirstLaunchTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.d=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(am,'MODELS_DIR',self.d))
        self.stack.enter_context(patch.object(fl,'_STATE',{'status':'working','steps':{k:'pending' for k in fl.STEPS},'error':''}))
        self.stack.enter_context(patch.object(mm,'_TASK',{'status':'running'}))
        self.stack.enter_context(patch.object(fl,'settings',return_value=Mock(preload_on_start=False)))
        self.stack.enter_context(patch.object(fl,'_estimate',return_value={'remaining_bytes':100,'total_bytes':100}))
        mm._CANCEL.clear()
    def test_existing_all_no_download(self):
        with patch.object(fl,'_cached_apex',return_value=True),patch.object(am,'ollama_tags',return_value=[{'name':am.OLLAMA}]),patch.object(fl,'_speaker_ready',return_value=True),patch.object(mm,'_download') as w,patch.object(am,'ensure_ollama') as o,patch.object(am,'pull_ollama') as q,patch.object(am,'download_speaker') as s:
            fl._worker(True,'');self.assertTrue(fl.ready());self.assertTrue((self.d/'ollama-model.ok').exists());self.assertFalse(any(m.called for m in (w,o,q,s)))
    def test_only_missing_in_order(self):
        events=[];flags={'turbo':False,'ollama':False,'qwen':False,'speaker':False}
        def done(key):events.append(key);flags[key]=True
        with patch.object(fl,'_cached_apex',side_effect=lambda:flags['turbo']),patch.object(am,'ollama_tags',side_effect=lambda:([{'name':am.OLLAMA}] if flags['qwen'] else []) if flags['ollama'] else None),patch.object(am,'ollama_exe',return_value=None),patch.object(fl,'_speaker_ready',side_effect=lambda:flags['speaker']),patch.object(am,'speaker_runtime_ready',return_value=True),patch.object(mm,'_download',side_effect=lambda *a,**kw:done('turbo')) as w,patch.object(am,'ensure_ollama',side_effect=lambda *a:done('ollama')),patch.object(am,'pull_ollama',side_effect=lambda *a:done('qwen')),patch.object(am,'download_speaker',side_effect=lambda *a:done('speaker')) as s:
            fl._worker(False,'');self.assertEqual(events,[]);self.assertEqual(fl.state()['status'],'missing');
            for i,key in enumerate(fl.STEPS):
                fl._worker(True,'hf_test',key);self.assertEqual(len(events),i+1)
                self.assertEqual(fl.ready(),i==2)
            self.assertEqual(events,['turbo','ollama','qwen']);s.assert_not_called();w.assert_called_once_with('hinglish-apex',token='hf_test');fl._worker(True,'');self.assertEqual(len(events),3)
    def test_retry_after_auth_failure(self):
        present=[False]
        def download(*args,**kw):
            if kw['token']=='hf_secret':raise RuntimeError('Download failed hf_secret')
            present[0]=True
        with patch.object(fl,'_cached_apex',side_effect=lambda:present[0]),patch.object(am,'ollama_tags',return_value=[{'name':am.OLLAMA}]),patch.object(mm,'_download',side_effect=download):
            fl._worker(True,'hf_secret','hinglish-apex');self.assertFalse(fl.ready());self.assertNotIn('hf_secret',fl.state()['error']);fl._worker(True,'hf_new','hinglish-apex');self.assertTrue(fl.ready())
    def test_gate_and_api_restrictions(self):
        c=TestClient(app);self.assertIn('setupRows',c.get('/').text)
        fl._STATE['status']='ready';self.assertIn('studioTab',c.get('/').text)
        for name in ('hinglish-apex',am.OLLAMA):
            self.assertEqual(c.post('/api/developer/action',json={'action':'download','model':name}).status_code,400)
        with patch('app.server.ensure_idle'),patch.object(mm,'start',return_value={'status':'running'}) as m:
            self.assertEqual(c.post('/api/developer/action',json={'action':'download','model':'large-v3-turbo'}).status_code,200);m.assert_called_once()
    def test_local_speaker_adoption(self):
        with patch.object(am,'speaker_runtime_ready',return_value=True):
            p=am.speaker_dir();p.mkdir()
            for f in ('config.yaml','embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz'):
                dest=p/f;dest.parent.mkdir(exist_ok=True);dest.write_text('fixture')
            self.assertTrue(fl._speaker_ready());self.assertTrue(am.speaker_path())

@unittest.skipIf(sync_playwright is None,'Optional browser test')
class FirstLaunchUI(unittest.TestCase):
    def test_wizard_and_model_controls(self):
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium') or None,args=['--no-sandbox']);page=browser.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.set_content((STATIC_DIR/'setup.html').read_text().replace('<script src="/static/setup.js?v=433"></script>',''));page.evaluate('''()=>{window.v={status:'missing',steps:{'hinglish-apex':'missing',ollama:'ready','qwen3.5:4b':'ready'},task:{status:'done'}};window.fetch=async(path,opts)=>({ok:true,json:async()=>{if(path.includes('/logs'))return [];if(path.endsWith('/install')){window.sent=JSON.parse(opts.body);window.v={...v,status:'working',task:{status:'running',stage:'Downloading Apex'}};}return v;}});}''');page.add_script_tag(content=(STATIC_DIR/'setup.js').read_text());page.locator('#setupInstall').wait_for();page.wait_for_function("!document.getElementById('setupInstall').disabled");self.assertIn('Installed',page.locator('#setup-ollama').inner_text());page.locator('#setupToken').fill('hf_test');page.locator('#setupInstall').click();page.wait_for_function('window.sent?.token===\'hf_test\'');self.assertEqual(page.locator('#setupToken').input_value(),'');self.assertTrue(page.locator('#setupProgress').is_visible());self.assertEqual(page.locator('#studioTab').count(),0);self.assertEqual(errors,[]);browser.close()
