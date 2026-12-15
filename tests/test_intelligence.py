import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import job_manager as jm
from app.server import app
from app.models import VideoJob, AnalyzeRequest
from app.intelligence import discover, merge_candidates, find_segments
from app.diarization import label_segments

CAPS=[{'start':0,'end':10,'text':'The quiet insight','words':[{'word':'The','start':0,'end':1},{'word':'quiet insight','start':4,'end':10}]}, {'start':10,'end':22,'text':'A useful conclusion','words':[{'word':'A useful conclusion','start':10,'end':22}]}, {'start':35,'end':45,'text':'Another topic'}]

class IntelligenceTest(unittest.TestCase):
    def test_discovery_uses_validated_ids(self):
        seen=[]
        def model(name,prompt):
            seen.append(prompt)
            return {'clips':[{'first_id':0,'last_id':1,'score':91,'reason':'complete thought'},{'first_id':0,'last_id':900,'score':99},{'first_id':0,'last_id':0,'score':99},{'first_id':0,'last_id':1,'score':True}]}
        clips=discover(CAPS,50,'Talk','local','find quiet insights',18,40,ask=model)
        self.assertEqual(len(clips),1);self.assertEqual((clips[0].start,clips[0].end),(0,22));self.assertIn('find quiet insights',seen[0]);self.assertEqual(clips[0].semantic_score,91)
        self.assertEqual(len(merge_candidates(clips,clips,10)),1)
    def test_discovery_full_mode(self):
        self.assertEqual(AnalyzeRequest(ai_discovery=True,analysis_mode='fast').analysis_mode,'full')
        self.assertEqual(AnalyzeRequest(analysis_mode='fast').analysis_mode,'fast')
    def test_speaker_word_assignment(self):
        rows=label_segments(CAPS,[(0,2,'A'),(2,22,'B'),(35,45,'C')]);self.assertEqual([x['speaker'] for x in rows],['A','B','B','C']);self.assertEqual(rows[1]['text'],'quiet insight')
        result=find_segments(rows,50,'QUIET','B');self.assertEqual(result['total'],1);self.assertEqual(result['speakers'],['A','B','C']);self.assertEqual(result['segments'][0]['id'],1)
    def test_transcript_api_edit_and_persistence(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(jm,'JOBS_DIR',Path(folder)/'jobs'), patch.object(jm,'_JOBS',{}):
            path=Path(folder)/'video.mp4';path.write_bytes(b'mock')
            job=VideoJob(job_id='abcde123',url='',video_id='local',title='Talk',duration=50,authorized=True,video_path=str(path),status='ready',full_transcript_ready=True)
            jm._save_job(job);jm.store().save_transcript(job.job_id,CAPS)
            client=TestClient(app);base='/api/jobs/abcde123/transcript'
            response=client.get(base,params={'q':'conclusion'});self.assertEqual(response.status_code,200);self.assertEqual(response.json()['segments'][0]['id'],1)
            response=client.post(base+'/clip',json={'first_id':0,'last_id':1});self.assertEqual(response.status_code,200,response.text);clip=response.json()['clips'][0];self.assertEqual(clip['duration'],22);self.assertEqual(len(clip['words']),3)
            response=client.post(base+'/clip',json={'first_id':1,'last_id':1,'clip_id':clip['id']});self.assertEqual(response.status_code,200,response.text);self.assertEqual(jm.store().load(job.job_id).clips[0].start,10)
            self.assertEqual(client.post(base+'/clip',json={'first_id':2,'last_id':1}).status_code,400)
            jm.get_job(job.job_id).status='rendering';self.assertEqual(client.post(base+'/clip',json={'first_id':0,'last_id':1}).status_code,409)
    def test_worker_discovery_and_speaker_persistence(self):
        import threading
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'video';path.write_bytes(b'x');job=VideoJob(job_id='abcde123',url='',video_id='',title='Talk');req=AnalyzeRequest(authorized=True,use_whisper=False,use_semantic=False,ai_discovery=True,speaker_diarization=True,max_clips=3,min_duration=8,max_duration=30)
            info=dict(video_path=path,duration=50,title='Talk',video_id='x',channel='',thumbnail='',heatmap=[],captions=CAPS)
            ai=discover(CAPS,50,'Talk','local','',8,30,ask=lambda *a:{'clips':[{'first_id':0,'last_id':1,'score':100}]})
            with patch.object(jm,'JOBS_DIR',Path(folder)/'jobs'),patch.object(jm,'_JOBS',{job.job_id:job}),patch.object(jm,'_CANCEL',{job.job_id:threading.Event()}),patch.object(jm,'local_video_info',return_value=info),patch.object(jm,'compute_audio_energy_curve',return_value=[.2]*50),patch.object(jm,'diarize',return_value=[(0,22,'A')]),patch.object(jm,'discover',return_value=ai),patch.dict('os.environ',{'CLIPFORGE_OLLAMA_MODEL':'local'}):
                jm._run_analysis_worker(job.job_id,req,path,'Talk'); self.assertEqual(job.status,'ready',job.error);self.assertEqual(job.clips[0].semantic_score,100);self.assertEqual(jm.store().transcript(job.job_id)[0]['speaker'],'A')
