import json, threading
from pathlib import Path
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from app import ai_first, story_intelligence as si, transcript_quality as tq, job_manager as jm, advanced_models as am
from app.models import VideoJob, AnalyzeRequest, WordTiming
from app.server import app


def sample():
    return [{'start':i*3.,'end':(i+1)*3.,'text':f'Complete meaningful sentence about story {i//10} and point {i}.'} for i in range(30)]


def item(a,b,title,kind=None):
    data={'first_id':si.sid(a),'last_id':si.sid(b),'title':title,'summary':'A specific chapter','kind':kind} if kind else {'first_id':si.sid(a),'last_id':si.sid(b),'title':title,'score':90,'reason':'Setup and payoff'}
    return data


def test_replay_pair_fragments_zero_scores_failed_chapter(tmp_path):
    # Reproduce the observed 4.3.2 failure pattern, not invented recovered ASR text.
    calls=[]
    def ask(model,prompt,check,telemetry):
        calls.append(prompt)
        if 'Classify the video' in prompt:return {'category':'Comedy'}
        if 'Identify natural topic' in prompt:return {'topics':[item(0,9,'Bhoot','explanation'),item(10,19,'Sponsor','ad'),item(20,29,'Pret','explanation')]}
        if 'Reconcile adjacent' in prompt:return {'topics':json.loads(prompt.rsplit('\n',1)[-1])}
        if 'Independently review' in prompt:return {'review':dict(hook=0,context=0,completeness=0,payoff=0,value=0,standalone=False,exclude=False,reason='Needs context')}
        if 'Choose a complete' in prompt:return {'clips':[item(20,29,'Pret')]}
        if 'Pret' in prompt:raise json.JSONDecodeError('truncated','',0)
        return {'clips':[item(2,3,'Short fragment')]}
    result=ai_first.analyze(sample(),90,'Comedy','qwen3.5:4b','',8,120,ask=ask,cache_dir=tmp_path)
    assert result['clips'] and all(c.quality_review['review_required'] for c in result['clips'])
    assert all(c.duration>=8 and (c.end<=30 or c.start>=60) for c in result['clips'])
    assert any(c.start==0 and c.end==30 for c in result['clips'])
    assert any(p.get('context_expansion') for p in result['proposals'])
    assert any(p.get('origin')=='coverage_retry' for p in result['proposals'])
    assert any(x['status']=='excluded: ad' for x in result['coverage'])
    assert result['failed_batches']>=1


def test_transport_schema_and_no_thinking():
    response=Mock();response.__enter__=Mock(return_value=iter([json.dumps({'response':'{"clips":[]}', 'done':True,'done_reason':'stop'}).encode()]));response.__exit__=Mock(return_value=False)
    with patch.object(ai_first.OPENER,'open',return_value=response) as transport:
        assert ai_first.request('qwen3.5:4b','test',lambda:None,lambda x:None,schema=si.CLIP_FORMAT,attempt=1)=={'clips':[]}
        body=json.loads(transport.call_args.args[0].data)
        assert body['format']==si.CLIP_FORMAT and body['think'] is False and body['options']['num_predict']==1800
    assert not ai_first.schema_valid({'clips':[{'first_id':1}]},si.CLIP_FORMAT)


def test_turbo_error_has_redacted_reason_and_context(tmp_path,monkeypatch):
    caps=[{'start':0,'end':5,'text':'Normal speech with many words'}, {'start':5,'end':10,'text':'echo '*40}, {'start':10,'end':15,'text':'Normal ending with several words'}]
    monkeypatch.setenv('HF_TOKEN','hf_test_secret_12345');calls=[]
    def decode(path,a,b,model,**kw):
        calls.append((a,b,model))
        if model=='large-v3-turbo':raise RuntimeError('CUDA allocation failed hf_test_secret_12345')
        return '',[]
    with patch.object(tq.tr,'cached_model_path',return_value='local'),patch.object(tq.tr,'release_models') as release:
        fixed,report=tq.recover(tmp_path/'media',caps,15,'hinglish-apex',decode=decode)
    assert calls==[(2.5,12.5,'hinglish-apex'),(2.5,12.5,'large-v3-turbo')]
    release.assert_called_once();assert fixed[1]['text'].strip()==caps[1]['text'].strip()
    assert 'CUDA allocation failed' in report['attempts'][-1]['error'] and 'hf_test_secret' not in str(report)


def test_retry_ai_clones_transcript_and_zero_clip_report(tmp_path,monkeypatch):
    path=tmp_path/'media.mp4';path.write_bytes(b'local'); jid='aabbccdd'
    job=VideoJob(pipeline='ai_first',job_id=jid,url='',video_id='',title='Test',duration=90,video_path=str(path),authorized=True,status='error',full_transcript_ready=True,transcript_ranges=[(0,90)])
    monkeypatch.setattr(jm,'JOBS_DIR',tmp_path/'jobs');monkeypatch.setattr(jm,'EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr('app.server.EXPORTS_DIR',tmp_path/'exports');monkeypatch.setattr(jm,'_JOBS',{jid:job});monkeypatch.setattr(jm,'_CANCEL',{});monkeypatch.setattr(jm,'_SPEAKER_CANCEL',{})
    jm._save_job(job);jm.store().save_transcript(jid,sample())
    class SyncThread:
        def __init__(self,target,**kw):self.target=target
        def start(self):self.target()
    with patch.object(jm.threading,'Thread',SyncThread),patch.object(jm.am,'ollama_model',return_value='qwen3.5:4b'),patch.object(jm,'release_models'),patch.object(jm.dia,'release'),patch.object(jm.model_manager,'release_all'),patch.object(jm.model_manager,'busy',return_value=False),patch.object(jm,'transcribe_ranges') as asr,patch.object(jm,'download_youtube_video') as dl,patch.object(ai_first,'analyze',return_value={'category':'Test','topics':[],'clips':[],'failed_batches':1}) as analyze:
        # Exercise endpoint directly without starting a live thread; ASGI TestClient uses threads.
        new=jm.retry_ai_analysis(jid,AnalyzeRequest(pipeline='ai_first',authorized=True))
    asr.assert_not_called();dl.assert_not_called();assert analyze.call_args.kwargs['refresh']
    assert new.job_id!=jid and new.analysis_source_job==jid and new.report_ready and new.status=='error'
    assert jm.store().transcript(new.job_id)==sample() and jm.get_job(jid).status=='error'
    client=TestClient(app);response=client.get(f'/api/jobs/{new.job_id}/diagnostic-report');assert response.status_code==200
    assert 'ANALYSIS DIAGNOSTIC REPORT' in response.text and 'No completed export files' in response.text
    r=client.post(f'/api/jobs/{jid}/diagnostic-report');assert r.status_code==200 and r.json()['report_ready']


def test_old_model_never_satisfies_new_setup():
    with patch.object(am,'ollama_tags',return_value=[{'name':'qwen2.5:3b'}]):assert not am.ollama_model()
    with patch.object(am,'ollama_tags',return_value=[{'name':'qwen3.5:4b'}]):assert not am.ollama_model()
    with patch.object(am,'ollama_tags',return_value=[{'name':m} for m in am.REQUIRED_MODELS]):assert am.ollama_model()==am.OLLAMA
