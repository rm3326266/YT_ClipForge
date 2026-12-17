import os, tempfile, unittest, json, sys
from pathlib import Path
from unittest.mock import patch, Mock
from fastapi.testclient import TestClient
from app import advanced_models as am, model_manager as mm, diarization as dia
from app.server import app

class AdvancedModelsTests(unittest.TestCase):
    def test_persistent_configuration(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)),patch.dict(os.environ,{'CLIPFORGE_OLLAMA_MODEL':'','CLIPFORGE_DIARIZATION_MODEL':''}):
            self.assertEqual(am.ollama_model(),'');self.assertEqual(am.speaker_path(),'')
            (Path(d)/'ollama-model.ok').touch();self.assertEqual(am.ollama_model(),'')
            with patch.object(am,'ollama_tags',return_value=[{'name':m} for m in am.REQUIRED_MODELS]):self.assertEqual(am.ollama_model(),am.OLLAMA)
            p=am.speaker_dir();p.mkdir();(p/'config.yaml').write_text('config')
            for k in ('embedding','segmentation','plda'):
                (p/k).mkdir();(p/k/'weights').write_text('weights')
            am.speaker_runtime_marker().write_text(json.dumps({'python':sys.executable,'variant':'cpu'}))
            self.assertEqual(am.speaker_path(),'') # incomplete/failed download never advertised as ready
            for filename in ('embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz'):(p/filename).write_text('weights')
            self.assertEqual(am.speaker_path(),str(p))
            self.assertTrue(TestClient(app).get('/api/developer/ai-config').json()['diarization_configured'])
    def test_install_shared_environment(self):
        with tempfile.TemporaryDirectory() as d,patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_probe',side_effect=[False,False,True]):
            run=Mock();am.install_speaker(run,Mock(),cuda=False);calls=[c.args[0] for c in run.call_args_list]
            self.assertTrue(all(c[0]==sys.executable and 'venv' not in c for c in calls));self.assertTrue(am.speaker_runtime_ready())
    def test_download_token_only_in_environment(self):
        with tempfile.TemporaryDirectory() as d,patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_ready_path',return_value=True):
            run=Mock();am.download_speaker(run,Mock(),'hf_test_secret',True);self.assertNotIn('hf_test_secret',str(run.call_args.args));self.assertEqual(run.call_args.kwargs['env']['HF_TOKEN'],'hf_test_secret');self.assertTrue(run.call_args.kwargs['cancellable']);self.assertTrue((Path(d)/'speaker-weights.ok').exists())
    def test_ollama_download_and_preload(self):
        with tempfile.TemporaryDirectory() as d,patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'ollama_tags',return_value=[{'name':am.OLLAMA}]),patch.object(am,'request',return_value={'done':True}) as req:
            run=Mock();am.pull_ollama(run,Mock());self.assertTrue(run.call_args.kwargs['cancellable']);self.assertTrue((Path(d)/'ollama-model.ok').exists());am.preload_ollama();self.assertEqual(req.call_args.args[1]['keep_alive'],-1);am.release_ollama(am.OLLAMA);self.assertEqual(req.call_args.args[1]['keep_alive'],0)
    def test_worker_routes_and_validation(self):
        with patch.object(mm,'_TASK',{'status':'running'}),patch.object(am,'install_speaker') as install,patch.object(dia,'release'):
            mm._worker('install',am.SPEAKER);install.assert_called_once();self.assertEqual(mm.task()['status'],'done')
        with self.assertRaises(ValueError):mm.start('install','large-v3')
        with self.assertRaises(ValueError):mm.start('download',am.OLLAMA,'hf_secret')
        r=TestClient(app).post('/api/developer/action',json={'action':'install','model':'arbitrary'});self.assertEqual(r.status_code,422)
    def test_release_all(self):
        with patch.object(mm.tr,'release_models') as w,patch.object(dia,'release') as s,patch.object(am,'release_ollama') as o:
            mm.release_all();w.assert_called_once();s.assert_called_once();o.assert_called_once()

    def test_speaker_service_protocol(self):
        import io,json
        with tempfile.TemporaryDirectory() as d,patch.object(dia,'_load',return_value='pipeline') as load,patch.object(dia,'_infer') as infer,patch.object(dia.sys,'stdin',io.StringIO(json.dumps({'wav':'a.wav','output':'a.json'})+'\n'+json.dumps({'wav':'b.wav','output':'b.json'})+'\n')):
            dia._serve('local-model',d);self.assertTrue((Path(d)/'ready').is_file());load.assert_called_once_with('local-model');self.assertEqual(infer.call_count,2)
