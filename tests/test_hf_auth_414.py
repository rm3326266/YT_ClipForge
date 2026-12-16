import io, os, unittest
from unittest.mock import Mock, patch
from app import model_manager as mm, advanced_models as am
from fastapi.testclient import TestClient
from app.server import app

class HuggingFaceAuthTests(unittest.TestCase):
    def test_download_secret_only_in_child_environment(self):
        for name in ('hinglish-apex', 'large-v3-turbo'):
            secret='hf_test_SECRET123'
            proc=Mock(returncode=0);proc.poll.return_value=0;proc.stdout=io.StringIO('echo '+secret+'\n')
            with patch.object(mm.subprocess,'Popen',return_value=proc) as spawn,patch.object(mm.tr,'cached_model_path'),patch.object(mm,'log') as logger:
                mm._download(name,token=secret)
                self.assertEqual(spawn.call_args.kwargs['env']['HF_TOKEN'],secret)
                self.assertNotIn(secret,str(spawn.call_args.args))
                self.assertNotIn(secret,str(logger.call_args_list))
                self.assertIn('[credential redacted]',str(logger.call_args_list))
                self.assertNotIn(secret,str(mm.task()))
    def test_existing_environment_token_reused(self):
        proc=Mock(returncode=0);proc.poll.return_value=0;proc.stdout=io.StringIO('done')
        with patch.dict(os.environ,{'HF_TOKEN':'hf_existing_TEST'}),patch.object(mm.subprocess,'Popen',return_value=proc) as spawn,patch.object(mm.tr,'cached_model_path'):
            mm._download('hinglish-apex')
            self.assertEqual(spawn.call_args.kwargs['env']['HF_TOKEN'],'hf_existing_TEST')
    def test_large_model_action_accepts_token(self):
        with patch.object(mm,'_TASK',{'status':'idle'}),patch.object(mm.threading,'Thread') as thread:
            for action in ('download','refresh','repair'):
                mm._TASK['status']='idle';mm.start(action,'hinglish-apex','hf_test')
                self.assertEqual(thread.call_args.kwargs['args'],(action,'hinglish-apex','hf_test'))
                self.assertNotIn('hf_test',str(mm.task()))
            with self.assertRaises(ValueError):mm.start('preload','hinglish-apex','hf_test')
            with self.assertRaises(ValueError):mm.start('install',am.OLLAMA,'hf_test')
    def test_worker_forwards_token_for_repair(self):
        with patch.object(mm,'_TASK',{'status':'running'}),patch.object(mm,'_verify_or_repair',return_value='healthy') as repair:
            mm._worker('repair','hinglish-apex','hf_test')
            repair.assert_called_once_with('repair','hinglish-apex','hf_test')
            self.assertEqual(mm.task()['status'],'done')
    def test_developer_api_forwards_token(self):
        with patch('app.server.ensure_idle'),patch.object(mm,'start',return_value={'status':'running'}) as start:
            response=TestClient(app).post('/api/developer/action',json={'action':'download','model':'large-v3-turbo','token':'hf_test'})
            self.assertEqual(response.status_code,200)
            start.assert_called_once_with('download','large-v3-turbo','hf_test')
