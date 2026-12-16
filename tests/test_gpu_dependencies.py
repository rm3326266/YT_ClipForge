import tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch, Mock
from app import gpu_dependencies as gd, model_manager as mm, transcriber as tr
from app.server import app
from fastapi.testclient import TestClient

class GPUManagerTests(unittest.TestCase):
    def test_inventory_and_targeted_commands(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); present=root/'cudart64_12.dll';present.write_bytes(b'test')
            def distribution(name):
                if name=='nvidia-cuda-runtime-cu12':
                    fake=Mock(version='12.9.79',files=[present.name]);fake.locate_file.side_effect=lambda f:root/f;return fake
                if name=='nvidia-cublas-cu12':
                    fake=Mock(version='12.9.2.10',files=['cublas64_12.dll']);fake.locate_file.side_effect=lambda f:root/f;return fake
                raise gd.md.PackageNotFoundError(name)
            with patch.object(gd.md,'distribution',side_effect=distribution): rows=gd.inventory()
            self.assertTrue(rows[0]['ok']);self.assertFalse(rows[1]['ok']);self.assertFalse(rows[2]['ok'])
            cmds=gd.repair_commands(rows);self.assertEqual(len(cmds),2);self.assertIn('--force-reinstall',cmds[0]);self.assertNotIn('--force-reinstall',cmds[1]);self.assertEqual(cmds[1][-1],'nvidia-cudnn-cu12==9.29.0.40')
            self.assertEqual(gd.repair_commands([{'name':'arbitrary-package','ok':False}]),[])
    def test_recursive_dll_search(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bin=root/'nvidia'/'cublas'/'v12'/'somewhere';bin.mkdir(parents=True);(bin/'cublas64_12.dll').touch()
            self.assertEqual(tr._nvidia_dll_dirs(root),[bin.resolve()])
    def test_inference_success_and_failure(self):
        for failure in (False,True):
            with patch.object(mm,'_TASK',{'status':'running'}),patch.object(mm,'_GPU_REPORT',{}),patch.object(tr,'release_models'),patch.object(mm,'_run_gpu_command',side_effect=RuntimeError('GPU failed') if failure else None) as call:
                mm._worker('cuda_test','hinglish-apex');self.assertEqual(mm.task()['status'],'error' if failure else 'done');self.assertEqual(mm.status()['gpu_report']['inference']['ok'],not failure);self.assertEqual(call.call_args.args[0][-3:],['app.gpu_dependencies','--smoke','hinglish-apex'])
    def test_repair_no_arbitrary_command_api(self):
        r=TestClient(app).post('/api/developer/action',json={'action':'pip install anything','model':'hinglish-apex'});self.assertEqual(r.status_code,422)
    def test_repair_only_missing(self):
        from types import SimpleNamespace
        rows=[{'name':'nvidia-cuda-runtime-cu12','version':None,'ok':False}]
        with patch.object(mm,'os',SimpleNamespace(name='nt')),patch.object(mm,'_GPU_REPORT',{}),patch.object(mm,'_TASK',{'status':'running'}),patch.object(tr,'release_models'),patch.object(gd,'inventory',return_value=rows),patch.object(mm,'_run_gpu_command') as run,patch.object(mm,'_probe_cuda',side_effect=lambda:setattr(tr,'_CUDA_WORKS',True)),patch.object(tr,'_CUDA_WORKS',None),patch.object(tr,'_CUDA_REASON',''):
            mm._worker('repair_gpu','hinglish-apex');self.assertEqual(mm.task()['status'],'done');self.assertEqual(run.call_count,2);self.assertEqual(run.call_args_list[0].args[0][-1],'nvidia-cuda-runtime-cu12==12.9.79');self.assertEqual(run.call_args_list[1].args[0][-1],'check')
