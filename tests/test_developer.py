import tempfile, unittest, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from fastapi.testclient import TestClient
from app import dev_settings as ds, model_manager as mm, transcriber as tr, job_manager as jm
from app.models import VideoJob
from app.server import app

class DeveloperTests(unittest.TestCase):
    def test_settings_persist_and_validate(self):
        with tempfile.TemporaryDirectory() as d, patch.object(ds,'DATA_DIR',Path(d)),patch.object(ds,'_STATE',ds.DeveloperSettings()):
            cfg=ds.DeveloperSettings(cpu_threads=1,ram_gib=4,device='cpu',encoder='intel')
            ds.save_settings(cfg)
            self.assertEqual(ds.DeveloperSettings.model_validate_json((Path(d)/'developer.json').read_text()),cfg)
            self.assertEqual(ds.settings().encoder,'intel')
            with self.assertRaises(ValueError): ds.DeveloperSettings(cpu_threads=ds.CORES+1)
    def test_vram_admission(self):
        with patch.object(ds,'gpu_info',return_value={'devices':[{'name':'GPU','free_mib':3000}]}),patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':''}):
            self.assertTrue(ds.check_vram('large-v3-turbo')[0]);self.assertTrue(ds.check_vram('hinglish-apex')[0])
    def test_ram_budget(self):
        with patch.object(ds,'settings',return_value=ds.DeveloperSettings(ram_gib=1)),patch.object(ds,'memory_info',return_value={'available_gib':16}):
            with self.assertRaises(RuntimeError):ds.check_ram('hinglish-apex')
    def test_load_offline_switch_and_release(self):
        fake=Mock(); fake.WhisperModel.side_effect=lambda *a,**kw:Mock()
        cfg=ds.DeveloperSettings(device='cuda',cpu_threads=1)
        with patch.dict(sys.modules,{'faster_whisper':fake}),patch.object(tr,'settings',return_value=cfg),patch.object(tr,'cached_model_path',return_value='cached_path'),patch.object(tr,'_CACHED_MODELS',{}),patch.object(tr,'_CUDA_WORKS',True),patch.object(tr,'check_vram',return_value=(True,'ok')),patch.object(tr,'check_ram'):
            first,device=tr._get_whisper_model('hinglish-apex');self.assertEqual(device,'cuda')
            self.assertIs(tr._get_whisper_model('hinglish-apex')[0],first)
            second,_=tr._get_whisper_model('large-v3-turbo');first.model.unload_model.assert_called_once_with(to_cpu=False)
            self.assertTrue(fake.WhisperModel.call_args.kwargs['local_files_only']);self.assertEqual(fake.WhisperModel.call_args.args[0],'cached_path')
            tr.release_models();second.model.unload_model.assert_called_once_with(to_cpu=False);self.assertEqual(tr.loaded_models(),[])
    def test_missing_model_does_not_implicitly_download(self):
        with patch.object(tr,'cached_model_path',side_effect=RuntimeError('missing')):
            with self.assertRaisesRegex(RuntimeError,'Model Manager'):tr._get_whisper_model('hinglish-apex')
            r=TestClient(app).post('/api/jobs/analyze',json={'url':'https://youtu.be/example','authorized':True,'whisper_model':'hinglish-apex'})
            self.assertEqual(r.status_code,400);self.assertIn('not installed',r.json()['detail'])
    def test_busy_maintenance_blocks_settings(self):
        with patch.object(jm,'_JOBS',{'a':VideoJob(job_id='aabbccdd',url='',video_id='',title='test',status='analyzing')}):
            r=TestClient(app).put('/api/developer/settings',json=ds.DeveloperSettings().model_dump());self.assertEqual(r.status_code,409)
    def test_logs_redacted_and_incremental(self):
        ds.log('test','https://example.com/private hf_secret123');last=ds.logs()[-1]
        self.assertNotIn('hf_secret123',last['message']);self.assertNotIn('example.com',last['message']);self.assertEqual(ds.logs(last['id']),[])
    def test_preload_warmup(self):
        model=Mock();model.transcribe.return_value=(iter([]),None)
        with patch.object(mm,'_TASK',{'status':'running'}),patch.object(tr,'_get_whisper_model',return_value=(model,'cuda')):
            mm._worker('preload','hinglish-apex');self.assertEqual(mm.task()['status'],'done');model.transcribe.assert_called_once()
