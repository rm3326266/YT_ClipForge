import tempfile
import unittest
import threading
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from fastapi.testclient import TestClient
from app import ai_first, job_manager as jm, editor
from app.diagnostic_report import build_report, snapshot_candidate, REPORT_NAME
from app.models import VideoJob, ClipCandidate, ClipUpdateRequest, RenderSettings, WordTiming
from app.server import app


def make_job(tmp_path):
    source=tmp_path/'source.mp4'; source.write_bytes(b'test')
    c=ClipCandidate(id='clip_a',index=1,start=1,end=4,duration=3,score=83,status='accepted',title_idea='Original title',signals=['AI-first story discovery','interesting discussion'])
    c.discovery_snapshot=snapshot_candidate(c)
    return VideoJob(job_id='aabbccdd',url='https://example.test/?token=private',video_id='x',title='Hinglish talk',pipeline='ai_first',duration=10,video_path=str(source),authorized=True,status='ready',full_transcript_ready=True,transcript_ranges=[(0,10)],ai_model_used='qwen2.5:3b',clips=[c])


def transcript():
    return [{'start':0,'end':3,'text':'outside नमस्ते duniya','words':[{'start':0,'end':.5,'word':'outside'},{'start':1,'end':2,'word':'नमस्ते'},{'start':2,'end':3,'word':'duniya'}]}, {'start':3,'end':5,'text':'keep last', 'words':[{'start':3,'end':4,'word':'keep'},{'start':4,'end':5,'word':'last'}]}, {'start':7,'end':9,'text':'unselected '+ 'long text '*80}]


def _test_full_utf8_and_actual_trim_and_manual_captions(tmp_path):
    job=make_job(tmp_path); c=job.clips[0]
    c.start,c.end,c.duration=1,5,4; c.title_idea='Edited title'
    c.render_status='done'; c.export_path=str(tmp_path/'clip_a_short.mp4');Path(c.export_path).touch()
    c.render_details={'start':1.5,'duration':2.5,'caption_mode':'manual','caption_style':'clean','caption_events':[{'start':'0:00:00.00','end':'0:00:01.00','ass_text':'Edited caption'}]}
    report=build_report(job,transcript(),[c.id],'done')
    assert 'unselected '+'long text '*79 in report
    assert 'Original title' in report and 'Edited title' in report
    assert 'Actual FFmpeg source range: 00:00:01.500 – 00:00:04.000' in report
    excerpt=report.split('Spoken source transcript:')[1].split('Final burned captions')[0]
    assert 'नमस्ते duniya' in excerpt and 'keep' in excerpt
    assert 'outside' not in excerpt and 'last' not in excerpt and 'Edited caption' not in excerpt
    assert 'Edited caption' in report and 'qwen2.5:3b' in report
    assert 'private' not in report


def _test_old_project_missing_words_and_redaction(tmp_path,monkeypatch):
    job=make_job(tmp_path);c=job.clips[0]; c.discovery_snapshot=None
    c.render_status='done'; c.export_path=str(tmp_path/'clip_a_short.mp4');Path(c.export_path).touch()
    monkeypatch.setenv('HF_TOKEN','hf_test_secret_12345'); job.warnings=['HF_TOKEN=hf_test_secret_12345','Bearer abc12345','password: "hidden words"']
    job.full_transcript_ready=False
    report=build_report(job,[{'start':0,'end':5,'text':'full segment'}],[c.id],'partial')
    assert 'exact boundary words unavailable' in report and 'older project' in report and 'older export' in report
    assert 'full source transcription not confirmed' in report
    for secret in ['hf_test_secret_12345','abc12345','hidden words']:assert secret not in report


def _test_original_snapshot_persisted_and_report_api(tmp_path,monkeypatch):
    job=make_job(tmp_path); monkeypatch.setattr(jm,'JOBS_DIR',tmp_path/'jobs');monkeypatch.setattr(jm,'EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr('app.server.EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr(jm,'_JOBS',{job.job_id:job})
    jm._save_job(job); jm.store().save_transcript(job.job_id,transcript())
    c=jm.update_clip(job.job_id,'clip_a',ClipUpdateRequest(start=2,end=5,title_idea='Edited'))
    assert c.discovery_snapshot['start']==1 and c.discovery_snapshot['title']=='Original title'
    client=TestClient(app); url=f'/api/jobs/{job.job_id}/diagnostic-report'
    assert client.get(url).status_code==404
    job.status='rendering'; assert client.get(url).status_code==409
    fields=jm._write_diagnostic_report(job,['clip_a'],'error');assert fields['report_ready']
    jm._update_job(job.job_id,status='error',**fields); jm._JOBS.clear()
    response=client.get(url);assert response.status_code==200 and 'attachment' in response.headers['content-disposition']
    assert 'No completed export files' in response.text
    assert response.content==(tmp_path/'exports'/job.job_id/REPORT_NAME).read_bytes()


def _test_partial_cancel_and_report_failure_do_not_invalidate_export(tmp_path,monkeypatch):
    job=make_job(tmp_path); c=job.clips[0]
    c2=c.model_copy(deep=True,update={'id':'clip_b','index':2,'render_status':'queued'});job.clips.append(c2)
    monkeypatch.setattr(jm,'JOBS_DIR',tmp_path/'jobs');monkeypatch.setattr(jm,'EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr(jm,'_JOBS',{job.job_id:job});monkeypatch.setattr(jm,'_CANCEL',{job.job_id:threading.Event()});monkeypatch.setattr(jm.model_manager,'release_all',lambda:None)
    job.status='rendering'; jm._save_job(job); jm.store().save_transcript(job.job_id,transcript())
    export=tmp_path/'clip_a_short.mp4';export.touch()
    def fake_render(source,jid,clip,settings,**kw):
        if clip.id=='clip_b':raise RuntimeError('test failure')
        return export
    monkeypatch.setattr(jm,'render_short_clip',fake_render)
    jm._run_render_worker(job.job_id,['clip_a','clip_b'],RenderSettings(burn_captions=False))
    assert job.status=='partial' and job.report_ready
    report=(tmp_path/'exports'/job.job_id/REPORT_NAME).read_text(encoding='utf-8');assert 'test failure' in report and 'Latest batch outcome: partial' in report
    job.status='rendering';c2.render_status='queued';jm._CANCEL[job.job_id].set()
    jm._run_render_worker(job.job_id,['clip_b'],RenderSettings(burn_captions=False))
    assert job.status=='cancelled' and job.report_ready and c.render_status=='done'
    assert 'Latest batch outcome: cancelled' in (tmp_path/'exports'/job.job_id/REPORT_NAME).read_text(encoding='utf-8')
    with patch.object(jm,'build_report',side_effect=OSError('disk')):
        fields=jm._write_diagnostic_report(job,['clip_a'],'done')
    assert not fields['report_ready'] and fields['report_error'] and export.exists() and c.render_status=='done'


def _test_raw_ai_proposals_include_invalid_and_cached(tmp_path,monkeypatch):
    monkeypatch.setattr(ai_first,'device_info',lambda _: 'mock')
    rows=[{'start':i*10,'end':(i+1)*10,'text':f'story {i}'} for i in range(5)]
    def ask(model,prompt,check,report):
        if 'Classify the video' in prompt:return {'category':'Talk'}
        if 'Identify natural topic' in prompt:return {'topics':[]}
        if 'Repair these rejected' in prompt:return {'clips':[]}
        if 'Independently review' in prompt:return {'review':dict(hook=85,context=90,completeness=90,payoff=90,value=90,standalone=True,exclude=False)}
        return {'clips':[{'first_id':'SEG_0000','last_id':'SEG_0002','score':90,'title':'Story','reason':'Full reason '*30},{'first_id':'SEG_0000','last_id':'SEG_0000','score':70},{'first_id':-1,'last_id':3,'score':80}]}
    result=ai_first.analyze(rows,50,'Talk','qwen','',18,56,ask=ask,cache_dir=tmp_path)
    assert len(result['clips'])==1 and len(result['proposals'])==3
    assert result['proposals'][0]['reason']=='Full reason '*30
    assert result['proposals'][1]['validation']=='outside duration bounds'
    assert result['proposals'][2]['validation']=='invalid IDs'
    cached=ai_first.analyze(rows,50,'Talk','qwen','',18,56,ask=lambda *a: (_ for _ in ()).throw(AssertionError('unexpected request')),cache_dir=tmp_path)
    assert [p['validation'] for p in result['proposals']]==[p['validation'] for p in cached['proposals']]


def _test_renderer_captures_final_ass_and_trim(tmp_path,monkeypatch):
    job=make_job(tmp_path); c=job.clips[0]; c.caption_overrides=[WordTiming(word='Manual text',start=1,end=3)]
    monkeypatch.setattr(editor,'EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr(editor,'probe_video_dimensions',lambda _: (320,180,24));monkeypatch.setattr(editor,'_trim_edge_silence',lambda *a:(1.5,3.5));monkeypatch.setattr(editor,'encoder_order',lambda *a:['libx264'])
    def encode(cmd,duration,callback,cancel,cwd,stage,encoder):
        from subprocess import CompletedProcess
        Path(cmd[-1]).touch();return CompletedProcess(cmd,0,'','')
    monkeypatch.setattr(editor,'_run_progress',encode)
    editor.render_short_clip(Path(job.video_path),job.job_id,c,RenderSettings(layout='blur_bg',trim_silence=True,face_tracking='off'))
    assert c.render_details['start']==1.5 and c.render_details['duration']==2
    assert c.render_details['caption_events']==[{'start':'0:00:00.00','end':'0:00:01.50','ass_text':'Manual text'}]
    c.caption_overrides=[]
    editor.render_short_clip(Path(job.video_path),job.job_id,c,RenderSettings(layout='blur_bg',face_tracking='off'))
    assert c.render_details['caption_events']==[]


class DiagnosticReportTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))

    def setattr(self,target,name,value=None):
        if isinstance(target,str): self.stack.enter_context(patch(target,name))
        else: self.stack.enter_context(patch.object(target,name,value))

    def setenv(self,key,value):
        import os
        self.stack.enter_context(patch.dict(os.environ,{key:value}))

    def test_full_utf8_and_actual_trim_and_manual_captions(self):
        _test_full_utf8_and_actual_trim_and_manual_captions(self.root)

    def test_old_project_missing_words_and_redaction(self):
        _test_old_project_missing_words_and_redaction(self.root,self)

    def test_original_snapshot_persisted_and_report_api(self):
        _test_original_snapshot_persisted_and_report_api(self.root,self)

    def test_partial_cancel_and_report_failure_do_not_invalidate_export(self):
        _test_partial_cancel_and_report_failure_do_not_invalidate_export(self.root,self)

    def test_raw_ai_proposals_include_invalid_and_cached(self):
        _test_raw_ai_proposals_include_invalid_and_cached(self.root,self)

    def test_renderer_captures_final_ass_and_trim(self):
        _test_renderer_captures_final_ass_and_trim(self.root,self)
