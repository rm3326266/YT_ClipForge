import json
from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import job_manager as jm
from app.models import VideoJob, ClipCandidate, ClipUpdateRequest
from app.server import app

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.jobs=self.root/'jobs'; self.jobs.mkdir()
        self.source=self.root/'video.mp4'; self.source.write_bytes(b'fixture')
        self.patches=[patch.object(jm,'JOBS_DIR',self.jobs),patch.object(jm,'_JOBS',{}),patch.object(jm,'_CANCEL',{})]
        for p in self.patches:p.start()
        self.client=TestClient(app)
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def job(self,jid='abcd1234',status='ready'):
        return VideoJob(job_id=jid,url='',video_id='source',title='Podcast',channel='Local source',duration=20,status=status,progress=100,authorized=True,video_path=str(self.source),use_whisper=False,clips=[ClipCandidate(id='clip_1',index=1,start=2,end=8,duration=6,score=88,status='accepted')])
    def test_legacy_migration_idempotent_and_preserved(self):
        j=self.job(); path=self.jobs/f'{j.job_id}.json'; path.write_text(j.model_dump_json())
        transcript=[{'start':1,'end':10,'text':'hello','words':[{'word':'hello','start':3,'end':4}]}]
        path.with_suffix('.transcript').write_text(json.dumps(transcript)); original=path.read_bytes()
        self.assertEqual(len(jm.load_all_jobs()),1); self.assertEqual(jm.store().transcript(j.job_id),transcript)
        jm.update_clip(j.job_id,'clip_1',ClipUpdateRequest(start=3,end=9)); jm._JOBS.clear()
        self.assertEqual(jm.get_job(j.job_id).clips[0].words[0].word,'hello')
        self.assertEqual(jm.get_job(j.job_id).clips[0].start,3)
        self.assertEqual(path.read_bytes(),original); self.assertEqual(len(jm.load_all_jobs()),1)
        with closing(sqlite3.connect(jm.store().path)) as db:
            self.assertEqual(db.execute('PRAGMA user_version').fetchone()[0],2)
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0],'ok')
    def test_project_status_and_rename_persist(self):
        j=self.job(); jm._save_job(j)
        self.assertEqual(self.client.patch(f'/api/projects/{j.job_id}',json={'name':'Episode 1'}).status_code,200)
        self.assertEqual(self.client.patch(f'/api/projects/{j.job_id}',json={'name':'  '}).status_code,400)
        j=jm.get_job(j.job_id);j.status='done';j.clips[0].render_status='done';jm._save_job(j);jm._JOBS.clear()
        p=self.client.get('/api/projects').json()[0]
        self.assertEqual((p['name'],p['status'],p['accepted_count'],p['exported_count']),('Episode 1','done',1,1))
    def test_library_deduplicates_source_and_reports_missing(self):
        for jid in ('abcd1234','abcd1235'):jm._save_job(self.job(jid))
        videos=self.client.get('/api/library').json();self.assertEqual(len(videos),1);self.assertEqual(videos[0]['project_count'],2)
        self.assertTrue(videos[0]['available']);self.source.unlink();self.assertFalse(self.client.get('/api/library').json()[0]['available'])
        self.assertEqual(self.client.post(f"/api/library/{videos[0]['id']}/analyze",json={'authorized':True,'use_whisper':False}).status_code,404)
    def test_reuse_creates_independent_project_without_transfer(self):
        j=self.job();jm._save_job(j);vid=self.client.get('/api/library').json()[0]['id']
        self.assertEqual(self.client.post(f'/api/library/{vid}/analyze',json={'use_whisper':False}).status_code,400)
        with patch('app.job_manager.threading.Thread') as thread:
            result=self.client.post(f'/api/library/{vid}/analyze',json={'authorized':True,'use_whisper':False})
            self.assertEqual(result.status_code,200,result.text); new=result.json();self.assertNotEqual(new['job_id'],j.job_id)
            self.assertEqual(thread.call_args.kwargs['args'][2],self.source)
            self.assertEqual(self.client.post(f'/api/library/{vid}/analyze',json={'authorized':True,'use_whisper':False}).status_code,409)
        self.assertEqual(len(self.client.get('/api/projects').json()),2)
    def test_restart_recovery_and_no_new_json(self):
        j=self.job(status='rendering');j.clips[0].render_status='rendering';jm._save_job(j)
        self.assertFalse(list(self.jobs.glob('*.json')))
        self.assertEqual(jm.get_job(j.job_id).status,'interrupted');self.assertEqual(jm.get_job(j.job_id).clips[0].render_status,'error')
    def test_no_fifteen_project_limit(self):
        for i in range(18):jm._save_job(self.job(f'{i:08x}'))
        self.assertEqual(len(self.client.get('/api/projects').json()),18)
        self.assertEqual(len(self.client.get('/api/jobs').json()),15)

if __name__=='__main__': unittest.main()
