import contextlib, io, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from huggingface_hub import constants
import huggingface_hub as hf
from app import transcriber as tr, download_telemetry as dt
from app.dev_settings import MODEL_REPOS

class SnapshotCacheTests(unittest.TestCase):
    def snapshot(self,root,model='hinglish-apex',rev='a'*40,complete=True):
        repo=Path(root)/('models--'+MODEL_REPOS[model].replace('/','--'))
        path=repo/'snapshots'/rev;path.mkdir(parents=True)
        for name in ('config.json','tokenizer.json','model.bin'):
            if complete or name!='model.bin':(path/name).write_bytes(b'fixture')
        return repo,path
    def test_commit_pinned_cache_without_main_ref_all_models(self):
        with tempfile.TemporaryDirectory() as d,patch.object(constants,'HF_HUB_CACHE',d):
            for model in MODEL_REPOS:
                repo,path=self.snapshot(d,model)
                self.assertFalse((repo/'refs'/'main').exists())
                self.assertEqual(tr.cached_model_path(model),str(path))
    def test_main_ref_preferred(self):
        with tempfile.TemporaryDirectory() as d,patch.object(constants,'HF_HUB_CACHE',d):
            repo,main=self.snapshot(d);_,other=self.snapshot(d,rev='b'*40)
            (repo/'refs').mkdir();(repo/'refs'/'main').write_text(main.name)
            self.assertEqual(tr.cached_model_path('hinglish-apex'),str(main))
    def test_incomplete_main_uses_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as d,patch.object(constants,'HF_HUB_CACHE',d):
            repo,partial=self.snapshot(d,complete=False);_,complete=self.snapshot(d,rev='b'*40)
            (repo/'refs').mkdir();(repo/'refs'/'main').write_text(partial.name)
            self.assertEqual(tr.cached_model_path('hinglish-apex'),str(complete))
    def test_missing_files_rejected(self):
        with tempfile.TemporaryDirectory() as d,patch.object(constants,'HF_HUB_CACHE',d):
            self.snapshot(d,complete=False)
            with self.assertRaisesRegex(RuntimeError,'No complete local'):tr.cached_model_path('hinglish-apex')
    def test_transfer_rejects_wrong_file_size(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'model.bin';f.write_bytes(b'123')
            with patch.object(dt,'hf_manifest',return_value=('sha',[('model.bin',5,False)])),patch.object(hf,'hf_hub_download',return_value=str(f)),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'size verification failed'):dt.hf_transfer('repo')
