import json, subprocess, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.server import app
from app import job_manager as jm
from app.models import ClipCandidate, ClipStatus, RenderSettings, RenderRequest, VideoJob, ClipUpdateRequest
from app.config import get_ffmpeg_exe
from app.scorer import generate_candidate_clips

class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.patches=[patch.object(jm,'JOBS_DIR',self.root/'jobs'),patch.object(jm,'EXPORTS_DIR',self.root/'exports'),patch.object(jm,'_JOBS',{}),patch.object(jm,'_CANCEL',{}),patch('app.editor.EXPORTS_DIR',self.root/'exports'),patch('app.server.DOWNLOADS_DIR',self.root/'downloads'),patch('app.server.EXPORTS_DIR',self.root/'exports')]
        for p in self.patches:p.start()
        jm.JOBS_DIR.mkdir();self.client=TestClient(app)
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()
    def make_job(self,source=None):
        j=VideoJob(job_id='aabbccdd',url='',video_id='test',title='Test',duration=8,status='ready',video_path=str(source or self.root/'dummy.mp4'),authorized=True,use_whisper=False,clips=[ClipCandidate(id=f'clip_{i:02}',index=i,start=(i-1)*2,end=(i-1)*2+1.25,duration=1.25,score=55,status=ClipStatus.accepted) for i in range(1,5)])
        jm._JOBS[j.job_id]=j;jm._save_job(j);return j
    def test_invalid_requests(self):
        j=self.make_job(); jid=j.job_id
        self.assertEqual(self.client.post('/api/jobs/analyze',json={'url':'https://example.com','authorized':True}).status_code,400)
        self.assertEqual(self.client.post('/api/jobs/analyze',json={'url':'https://youtube.com/watch?v=abc'}).status_code,400)
        self.assertEqual(self.client.patch(f'/api/jobs/{jid}/clips/clip_01',json={'start':9}).status_code,400)
        self.assertEqual(self.client.post(f'/api/jobs/{jid}/render',json={'clip_ids':['missing']}).status_code,400)
        self.assertEqual(self.client.get('/api/jobs/not-a-job').status_code,400)
        self.assertEqual(self.client.get('/api/jobs',headers={'Host':'evil.test'}).status_code,403)
    def test_interrupted_recovery(self):
        j=self.make_job();j.status='rendering';j.clips[0].render_status='rendering';jm._save_job(j);jm._JOBS.clear()
        new=jm.get_job(j.job_id);self.assertEqual(new.status,'interrupted');self.assertEqual(new.clips[0].render_status,'error')
    def test_no_forced_high_score_and_no_large_overlap(self):
        clips=generate_candidate_clips(180,'Quiet source',[],[0.01]*180,[],max_clips=5)
        self.assertTrue(clips);self.assertTrue(all(c.score<20 for c in clips))
        for a in clips:
            for b in clips:
                if a is not b:self.assertLessEqual(max(0,min(a.end,b.end)-max(a.start,b.start))/min(a.duration,b.duration),.25)
    def test_four_clip_real_batch(self):
        src=self.root/'source.mp4'
        subprocess.run([get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=320x180:rate=24:duration=8','-f','lavfi','-i','sine=frequency=440:duration=8','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(src)],check=True,timeout=60)
        j=self.make_job(src)
        j.full_transcript_ready=True; j.use_whisper=True; j.transcript_ranges=[(0,8)]; jm._save_job(j)
        jm.store().save_transcript(j.job_id,[{'start':i*2,'end':i*2+1,'text':f'Original speech {i} नमस्ते'} for i in range(4)])
        req=RenderRequest(settings=RenderSettings(layout='smart_crop',filter_preset='none',burn_captions=False,show_hook_banner=False,normalize_audio=False,use_nvenc=False,fps=24,subtle_zoom=True))
        jm.start_render_job(j.job_id,req)
        with self.assertRaises(jm.JobConflict):jm.start_render_job(j.job_id,req)
        deadline=time.monotonic()+100
        while j.status in jm._BUSY and time.monotonic()<deadline:time.sleep(.1)
        self.assertEqual(j.status,'done',[c.render_error for c in j.clips])
        self.assertEqual(sum(c.render_status=='done' for c in j.clips),4)
        self.assertTrue(all(Path(c.export_path).stat().st_size>1000 for c in j.clips))
        for c in j.clips:
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',c.export_path]))
            self.assertEqual((info['streams'][0]['width'],info['streams'][0]['height']),(1080,1920))
        result=self.client.get(f'/api/jobs/{j.job_id}/exports/clip_01',headers={'Range':'bytes=-16'});self.assertEqual(result.status_code,206);self.assertEqual(len(result.content),16)
        result=self.client.get(f'/api/jobs/{j.job_id}/exports/clip_01',headers={'Range':'bytes=bad'});self.assertEqual(result.status_code,416)
        self.assertTrue(j.report_ready,j.report_error)
        report=self.client.get(f'/api/jobs/{j.job_id}/diagnostic-report')
        self.assertEqual(report.status_code,200); self.assertIn('attachment',report.headers['content-disposition'])
        self.assertIn('Completed exports available: 4',report.text)
        for c in j.clips:
            self.assertIn(Path(c.export_path).name,report.text)
            self.assertEqual(c.render_details['caption_mode'],'disabled')
        for i in range(4):self.assertIn(f'Original speech {i} नमस्ते',report.text)
        jm._JOBS.clear(); self.assertTrue(jm.get_job(j.job_id).report_ready)
        self.assertEqual(self.client.get(f'/api/jobs/{j.job_id}/diagnostic-report').content,report.content)
        bundle=jm.create_bundle(j.job_id)
        import zipfile
        with zipfile.ZipFile(bundle) as z:self.assertEqual(len(z.namelist()),5)
    def test_local_import(self):
        src=self.root/'upload.mp4'
        subprocess.run([get_ffmpeg_exe(),'-v','error','-y','-f','lavfi','-i','testsrc2=size=320x180:rate=12:duration=4','-c:v','libx264',str(src)],check=True,timeout=30)
        with src.open('rb') as f:res=self.client.post('/api/jobs/import',files={'file':('video.mp4',f,'video/mp4')},data={'settings':json.dumps({'authorized':True,'use_whisper':False,'max_clips':1})})
        self.assertEqual(res.status_code,200,res.text);jid=res.json()['job_id'];deadline=time.monotonic()+20
        j=jm.get_job(jid)
        while j.status in jm._BUSY and time.monotonic()<deadline:time.sleep(.1)
        self.assertEqual(j.status,'ready',j.error);self.assertEqual(len(j.clips),1)
        library=self.client.get('/api/library').json();self.assertEqual(len(library),1)
        result=self.client.post(f"/api/library/{library[0]['id']}/analyze",json={'authorized':True,'use_whisper':False,'max_clips':1})
        self.assertEqual(result.status_code,200,result.text); second=jm.get_job(result.json()['job_id']);deadline=time.monotonic()+20
        while second.status in jm._BUSY and time.monotonic()<deadline:time.sleep(.1)
        self.assertEqual(second.status,'ready',second.error);self.assertNotEqual(second.job_id,j.job_id)
        self.assertEqual(second.video_path,j.video_path);self.assertEqual(self.client.get('/api/library').json()[0]['project_count'],2)

    def test_render_total_failure(self):
        j=self.make_job()
        with patch.object(jm,'render_short_clip',side_effect=RuntimeError('test failure')):
            jm.start_render_job(j.job_id,RenderRequest())
            deadline=time.monotonic()+5
            while j.status in jm._BUSY and time.monotonic()<deadline:time.sleep(.05)
        self.assertEqual(j.status,'error'); self.assertTrue(all(c.render_status=='error' for c in j.clips))

if __name__=='__main__':unittest.main()
