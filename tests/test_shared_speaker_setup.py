import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import Mock, patch
from app import advanced_models as am, setup_speaker as ss

class SharedSpeakerSetup(unittest.TestCase):
    def test_fresh_install_and_repeat(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)):
            run=Mock()
            with patch.object(am,'speaker_probe',side_effect=[False,False,True]):
                am.install_speaker(run,Mock(),cuda=True)
            commands=[c.args[0] for c in run.call_args_list]
            self.assertTrue(all(c[0]==sys.executable for c in commands))
            self.assertTrue(any('https://download.pytorch.org/whl/cu128' in c for c in commands))
            self.assertTrue(am.speaker_runtime_ready())
            run.reset_mock()
            with patch.object(am,'speaker_probe',return_value=True): am.install_speaker(run,Mock(),cuda=True)
            self.assertEqual(run.call_count,1)
            self.assertIn('torch.cuda.is_available()',run.call_args.args[0][-1])
    def test_existing_torch_only_installs_missing_speaker_deps(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_probe',side_effect=[False,True,True]):
            run=Mock();am.install_speaker(run,Mock(),cuda=False)
            self.assertEqual(run.call_count,1)
            self.assertIn(str(am.BASE_DIR/'requirements-diarization.txt'),run.call_args.args[0])
            self.assertIn(str(am.BASE_DIR/'requirements.txt'),run.call_args.args[0])
            self.assertNotIn('--force-reinstall',run.call_args.args[0])
    def test_legacy_marker_not_trusted_weights_preserved(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_ready_path',return_value=True),patch.dict(am.os.environ,{'CLIPFORGE_DIARIZATION_MODEL':''}):
            p=Path(d);(p/'speaker-runtime.ok').write_text('cuda');(p/'speaker-weights.ok').write_text('ok')
            am.speaker_dir().mkdir();weights=am.speaker_dir()/'weights';weights.write_bytes(b'original')
            self.assertFalse(am.speaker_runtime_ready());self.assertEqual(am.speaker_path(),'')
            with patch.object(am,'speaker_probe',return_value=True): am.install_speaker(Mock(),Mock(),cuda=False)
            self.assertEqual(am.speaker_path(),str(am.speaker_dir()));self.assertEqual(weights.read_bytes(),b'original')
    def test_failed_validation_does_not_mark_ready(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_probe',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'could not be verified'):am.install_speaker(Mock(),Mock(),cuda=False)
            self.assertFalse(am.speaker_runtime_ready())
    def test_explicit_repair_reinstalls(self):
        with tempfile.TemporaryDirectory() as d, patch.object(am,'MODELS_DIR',Path(d)),patch.object(am,'speaker_probe',return_value=True):
            run=Mock();am.install_speaker(run,Mock(),cuda=False,repair=True)
            self.assertTrue(any('--force-reinstall' in c.args[0] for c in run.call_args_list))
    def test_setup_routes_to_same_installer(self):
        with patch.object(sys,'argv',['setup_speaker','--gpu','--repair']),patch.object(ss,'install_speaker') as installer:
            self.assertEqual(ss.main(),0);self.assertEqual(installer.call_args.kwargs,{'repair':True,'cuda':True})
        with patch.object(sys,'argv',['setup_speaker']),patch.object(ss,'install_speaker',side_effect=RuntimeError('failed')):
            self.assertEqual(ss.main(),1)
    def test_batch_uses_main_venv(self):
        script=(am.BASE_DIR/'setup.bat').read_text()
        self.assertIn(r'.venv\Scripts\python.exe -m app.setup_speaker',script)
        self.assertNotIn('speaker-env',script)
