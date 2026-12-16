import json
import sqlite3
import threading
from pathlib import Path
from unittest.mock import patch, Mock
import pytest
from fastapi.testclient import TestClient
from app.source_cache import youtube_id
from app.database import Store
from app.models import VideoJob, AnalyzeRequest, ClipCandidate, WordTiming
from app import job_manager as jm, dependency_manager as dm, transcriber as tr
from app.server import app

KEY='izb6NYvXu0U'
URL='https://youtu.be/'+KEY

def make_job(path,jid='abcd1234',resolution=720):
    return VideoJob(job_id=jid,pipeline='ai_first',url=URL,video_id=KEY,title='Test title',channel='Test channel',duration=20,video_path=str(path),source_resolution=resolution,authorized=True,status='ready',full_transcript_ready=True,clips=[ClipCandidate(id='clip_1',index=1,start=0,end=10,duration=10,score=80)])

def test_youtube_identity():
    for url in (URL+'?si=abc','https://www.youtube.com/watch?v='+KEY+'&t=12','https://m.youtube.com/shorts/'+KEY,'https://www.youtube.com/live/'+KEY):assert youtube_id(url)==KEY
    for url in ('https://youtube.com.evil.test/watch?v='+KEY,'http://youtu.be/'+KEY,'https://user@youtu.be/'+KEY,'https://youtu.be/'+KEY+'/extra','https://youtu.be/short','https://youtu.be:123/'+KEY):assert youtube_id(url) is None

def test_index_migrates_v1_and_survives_deletion(tmp_path):
    path=tmp_path/'video.mp4';path.write_bytes(b'media')
    db=Store(tmp_path/'jobs');j=make_job(path);db.save(j);db.save_transcript(j.job_id,[{'text':'saved'}])
    # Reconstruct old schema from a stored project and verify backfill on opening v1.
    with sqlite3.connect(db.path) as conn:
        conn.execute('DROP TABLE youtube_cache');conn.execute('DROP TABLE deleted_projects');conn.execute('PRAGMA user_version=1')
    assert db.cached_youtube(KEY,720)['path']==str(path)
    assert db.cached_youtube(KEY,1080)['resolution']==720
    assert db.cached_youtube(KEY,480) is None
    db.legacy.mkdir();(db.legacy/f'{j.job_id}.json').write_text(j.model_dump_json())
    db.delete(j.job_id);db.migrate()
    assert db.load(j.job_id) is None and db.transcript(j.job_id) is None
    assert path.is_file() and db.cached_youtube(KEY,720) is not None
    assert db.videos()[0]['project_count']==0
    path.write_bytes(b'changed media');assert db.cached_youtube(KEY,720) is None

def test_cache_resolution_selection_and_unauthorized(tmp_path):
    db=Store(tmp_path/'jobs')
    a=tmp_path/'a.mp4';a.write_bytes(b'aaa');b=tmp_path/'b.mp4';b.write_bytes(b'bbb')
    db.save(make_job(a,resolution=480));j=make_job(b,'abcd1235',720);j.authorized=False;db.save(j)
    assert db.cached_youtube(KEY,1080)['resolution']==480
    j.authorized=True;db.save(j);assert db.cached_youtube(KEY,1080)['resolution']==720
    b.unlink();assert db.cached_youtube(KEY,720)['resolution']==480

@pytest.fixture
def isolated(tmp_path,monkeypatch):
    monkeypatch.setattr(jm,'JOBS_DIR',tmp_path/'jobs');monkeypatch.setattr(jm,'EXPORTS_DIR',tmp_path/'exports')
    monkeypatch.setattr(jm,'_JOBS',{});monkeypatch.setattr(jm,'_CANCEL',{});monkeypatch.setattr(jm,'_SPEAKER_CANCEL',{})
    monkeypatch.setattr(jm.model_manager,'busy',lambda:False)
    path=tmp_path/'video.mp4';path.write_bytes(b'fixture');j=make_job(path);jm._save_job(j);jm.store().save_transcript(j.job_id,[{'text':'saved'}]);return j,path

def test_url_worker_reuses_source_before_downloader(isolated):
    old,path=isolated;new=VideoJob(job_id='abcd1235',pipeline='ai_first',url=URL,video_id='',title='Loading',status='downloading',authorized=True,source_resolution=720)
    jm._JOBS[new.job_id]=new;jm._CANCEL[new.job_id]=threading.Event();jm._save_job(new)
    req=AnalyzeRequest(pipeline='ai_first',url='https://www.youtube.com/watch?v='+KEY,authorized=True,fresh_transcription=True)
    with patch.object(jm,'download_youtube_video') as download,patch.object(jm.am,'ollama_model',return_value='qwen3.5:4b'),patch.object(jm,'is_whisper_available',return_value=True),patch.object(jm.dia,'release'),patch.object(jm.am,'release_ollama'),patch.object(jm,'transcribe_ranges',return_value=[{'text':'fresh'}]) as asr,patch.object(jm.transcript_quality,'recover',return_value=([{'text':'fresh'}],{})) as recover,patch.object(jm,'release_models'),patch.object(jm,'_finish_ai_analysis') as finish:
        jm._run_analysis_worker(new.job_id,req)
    download.assert_not_called();assert asr.call_args.args[0]==path and asr.call_args.kwargs['refresh'] is True
    assert recover.call_args.kwargs['refresh'] is True and finish.call_args.kwargs['refresh'] is True
    assert new.title==old.title and new.transfer['cache_hit'] and new.video_id==KEY

def test_delete_endpoint_and_shared_source(isolated):
    old,path=isolated;other=make_job(path,'abcd1235');jm._save_job(other)
    client=TestClient(app);result=client.delete('/api/projects/'+old.job_id)
    assert result.status_code==200 and result.json()['source_preserved']
    assert client.get('/api/jobs/'+old.job_id).status_code==404
    assert jm.store().transcript(old.job_id) is None and path.is_file()
    assert client.get('/api/jobs/'+other.job_id).status_code==200
    assert jm.store().cached_youtube(KEY,720)
    jm.get_job(other.job_id).status='rendering'
    assert client.delete('/api/projects/'+other.job_id).status_code==409

def test_fresh_project_endpoint_preserves_original(isolated):
    old,path=isolated;client=TestClient(app)
    with patch('app.server.preflight_model'),patch.object(jm.threading,'Thread') as worker:
        result=client.post('/api/jobs/'+old.job_id+'/fresh-analysis',json={'pipeline':'ai_first','authorized':True})
        assert result.status_code==200,result.text
        args=worker.call_args.kwargs['args'];assert args[1].fresh_transcription and args[2]==path and args[4]['video_id']==KEY
    assert result.json()['job_id']!=old.job_id and jm.store().transcript(old.job_id)==[{'text':'saved'}]

def test_refresh_passed_through_asr(tmp_path):
    with patch.object(tr,'transcribe_clip_range',return_value=('hi',[WordTiming(word='hi',start=1,end=2)])) as call:
        tr.transcribe_ranges(tmp_path/'source.mp4',[(0,10)],'hinglish-apex',refresh=True)
        assert call.call_args.kwargs['refresh']

def test_dependency_repair_plan_and_log_hints(monkeypatch):
    monkeypatch.setattr(dm.sys,'prefix','venv');monkeypatch.setattr(dm.sys,'base_prefix','base')
    monkeypatch.setattr(dm,'installed',lambda name:'1.2.1')
    assert dm.repair_command('faster-whisper')[-1]=='faster-whisper==1.2.1'
    cmd=dm.repair_command('yt-dlp',True);assert '--upgrade' in cmd and '--force-reinstall' in cmd and 'uninstall' not in cmd
    assert '--no-deps' in cmd
    with pytest.raises(ValueError):dm.repair_command('torch',True)
    with pytest.raises(ValueError):dm.repair_command('evil-package',True)
    hints=dm.hints([{'message':'YouTube refused the media request (HTTP 403)' },{'message':"No module named 'av'"},{'message':'HTTP 429'}]);assert set(hints)=={'yt-dlp','av'}
    monkeypatch.setattr(dm,'_restart_required',False);run=Mock();dm.repair('yt-dlp',True,run);assert dm.restart_required() and run.call_count==2

def test_dependency_api_confirmation(isolated):
    c=TestClient(app);assert c.get('/api/developer/dependencies').status_code==200
    with patch.object(jm.model_manager,'start_dependency') as start:
        assert c.post('/api/developer/dependencies',json={'action':'repair','package':'yt-dlp'}).status_code==400;start.assert_not_called()
        start.return_value={'status':'running'}
        assert c.post('/api/developer/dependencies',json={'action':'repair','package':'yt-dlp','confirmed':True,'force':True}).status_code==200
        start.assert_called_once_with('repair','yt-dlp',True)


def test_fresh_asr_bypasses_existing_cache(tmp_path):
    from types import SimpleNamespace
    media=tmp_path/'media';media.write_bytes(b'fake')
    model=Mock();model.transcribe.return_value=([SimpleNamespace(text='hello',words=[SimpleNamespace(word='hello',start=.1,end=.5)])],None)
    with patch.object(tr,'DATA_DIR',tmp_path),patch.object(tr,'_extract_wav_slice'),patch.object(tr,'_get_whisper_model',return_value=(model,'cpu')):
        tr.transcribe_clip_range(media,0,2,'hinglish-apex')
        tr.transcribe_clip_range(media,0,2,'hinglish-apex')
        assert model.transcribe.call_count==1
        tr.transcribe_clip_range(media,0,2,'hinglish-apex',refresh=True)
        assert model.transcribe.call_count==2
