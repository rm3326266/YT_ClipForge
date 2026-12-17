import tempfile, unittest, hashlib, json, io, contextlib, shutil
from pathlib import Path
from unittest.mock import patch, Mock
from types import SimpleNamespace as NS
from app import cache_repair as cr, model_manager as mm, first_launch as fl, advanced_models as am, download_telemetry as dt
from app.models import AnalyzeRequest, VideoJob
from app.dev_settings import DeveloperSettings
from app.server import app, STATIC_DIR
from fastapi.testclient import TestClient

class Repair427Tests(unittest.TestCase):
    def test_only_damaged_or_missing_files(self):
        import huggingface_hub as hf
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);good=p/'model.bin';good.write_bytes(b'good');bad=p/'config.json';bad.write_text('bad!')
            fs=[NS(rfilename='model.bin',size=4,lfs=NS(sha256=hashlib.sha256(b'good').hexdigest()),blob_id=None),NS(rfilename='config.json',size=4,lfs=NS(sha256=hashlib.sha256(b'{}  ').hexdigest()),blob_id=None),NS(rfilename='tokenizer.json',size=2,lfs=None,blob_id=None)]
            with patch.object(hf.HfApi,'model_info',return_value=NS(sha='rev',siblings=fs)),patch.object(hf,'try_to_load_from_cache',side_effect=lambda r,n,**kw:str(p/n) if (p/n).exists() else None),patch.object(cr.tr,'cached_model_path',return_value=str(p)):
                plan=cr.hf_plan('hinglish-apex','hf_test')
            self.assertEqual(plan['remaining_bytes'],6);self.assertEqual([(f['name'],f['force']) for f in plan['files']],[('config.json',True),('tokenizer.json',False)])
            calls=[]
            def fetch(**kwargs):
                calls.append(kwargs);f=p/kwargs['filename'];f.write_bytes(b'{}  ' if kwargs['filename']=='config.json' else b'{}');return str(f)
            with patch.object(hf,'hf_hub_download',side_effect=fetch),contextlib.redirect_stdout(io.StringIO()):dt.hf_transfer('repo',repair_plan=plan)
            self.assertEqual([(c['filename'],c['force_download']) for c in calls],[('config.json',True),('tokenizer.json',False)])
    def test_healthy_repair_never_downloads(self):
        for name in ('hinglish-apex','large-v3-turbo',am.OLLAMA,am.SPEAKER):
            with patch.object(cr,'plan',return_value={'healthy':True,'files':[],'remaining_bytes':0}),patch.object(mm,'_run_gpu_command') as run,patch.object(mm,'_TASK',{'status':'running'}),patch.object(mm,'release_all') as release:
                mm._worker('repair',name);self.assertEqual(mm.task()['status'],'done');self.assertIn('No download',mm.task()['stage']);run.assert_not_called();release.assert_not_called()
    def test_verify_reports_size_without_downloading(self):
        with patch.object(cr,'plan',return_value={'healthy':False,'files':[{'name':'model.bin'}],'remaining_bytes':800000000}),patch.object(mm,'_run_gpu_command') as run,patch.object(mm,'_TASK',{'status':'running'}):
            mm._worker('verify','hinglish-apex');self.assertIn('800.0 MB',mm.task()['stage']);run.assert_not_called()
    def test_optional_community_without_setup_install(self):
        self.assertEqual(fl.STEPS,('hinglish-apex','ollama',*am.REQUIRED_MODELS));self.assertEqual(AnalyzeRequest().whisper_model,'hinglish-apex');self.assertEqual(DeveloperSettings().model,'hinglish-apex')
        with patch.object(mm,'_TASK',{'status':'running'}),patch.object(am,'speaker_runtime_ready',return_value=False),patch.object(am,'install_speaker') as install,patch.object(am,'download_speaker') as download:
            mm._worker('download',am.SPEAKER);self.assertIn('setup.bat',mm.task()['stage']);install.assert_not_called();download.assert_not_called()
    def test_qwen_checksum_and_quarantine(self):
        import os
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'OLLAMA_MODELS':d}):
            p=Path(d);blobs=p/'blobs';blobs.mkdir();manifest=p/'manifests/registry.ollama.ai/library/qwen3.5/4b';manifest.parent.mkdir(parents=True)
            good=hashlib.sha256(b'good').hexdigest();bad=hashlib.sha256(b'fine').hexdigest();(blobs/('sha256-'+good)).write_bytes(b'good');(blobs/('sha256-'+bad)).write_bytes(b'fail');manifest.write_text(json.dumps({'config':{'digest':'sha256:'+good,'size':4},'layers':[{'digest':'sha256:'+bad,'size':4}]}))
            plan=cr.qwen_plan('qwen3.5:4b');self.assertEqual(plan['remaining_bytes'],4);cr.quarantine_qwen(plan);self.assertTrue((blobs/('sha256-'+good)).exists());self.assertFalse((blobs/('sha256-'+bad)).exists());self.assertEqual(len(list(blobs.glob('*.clipforge-damaged-*'))),1)
    def test_refresh_never_downloads(self):
        with patch.object(mm,'inventory') as inventory,patch.object(mm,'_download') as download,patch.object(mm,'_TASK',{'status':'running'}):
            mm._worker('refresh','hinglish-apex');inventory.assert_called_once();download.assert_not_called()

class ManagerUI427(unittest.TestCase):
    def test_contextual_actions(self):
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium'),args=['--no-sandbox']);p=browser.new_page(viewport={'width':850,'height':550});p.set_default_timeout(5000);errors=[];p.on('pageerror',lambda e:errors.append(str(e)));p.set_content((STATIC_DIR/'index.html').read_text());p.add_style_tag(content=(STATIC_DIR/'styles.css').read_text())
            p.evaluate('''()=>{window.cfg={model:'hinglish-apex',device:'auto',encoder:'cpu',cpu_threads:4,ram_gib:0};window.task={status:'idle'};window.fetch=async path=>({ok:true,json:async()=>path==='/api/system'?{encoders:{},presets:[],content_profiles:{},turbo_installed:false,diarization_configured:false}:path==='/api/developer/models'?[{model:'hinglish-apex',installed:true},{model:'large-v3-turbo',installed:false},{model:'qwen3.5:4b',kind:'ollama',installed:true,runtime:true},{model:'community-1',kind:'speaker',installed:false,runtime:true}]:path.startsWith('/api/developer')?{settings:cfg,task,loaded:[],cores:8,gpu_packages:[],encoders:{}}:[]});}''')
            for script in ('ui-common','app','developer'):p.add_script_tag(content=(STATIC_DIR/(script+'.js')).read_text())
            p.locator('#developerTab').click();p.locator('.model-row').first.wait_for();self.assertEqual(p.locator('.model-row').count(),4);self.assertEqual(p.locator('#devModels button').filter(has_text='Download').count(),2);self.assertEqual(p.locator('#devModels button').filter(has_text='Install').count(),0);self.assertEqual(p.locator('#devModels button').filter(has_text='Repair runtime').count(),0);self.assertEqual(errors,[]);browser.close()
