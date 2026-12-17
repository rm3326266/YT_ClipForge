import json
from unittest.mock import patch,Mock
from app import modular_ai as m, ai_first, advanced_models as am
from app.worker_models import DEFAULT_ROLES,ADVANCED_MODEL,REQUIRED_MODELS
from app.dev_settings import DeveloperSettings


def caps():
    return [{'start':i*10,'end':(i+1)*10,'text':f'Part {i} contains a clearly explained joke and narrative.'} for i in range(12)]

def interval(a,b,**extra):return {'first_id':m.sid(a),'last_id':m.sid(b),**extra}
def chapter(a,b,title='Story'):return interval(a,b,title=title,summary='A complete explanation',kind='explanation')
def clip(a,b,score=90,confidence='high',standalone=True):return interval(a,b,title='A story',kind='explanation',standalone=standalone,confidence=confidence,score=score,reason='Setup and resolution')
def fake(calls):
    def ask(model,prompt,check,report,**kwargs):
        data=json.loads(prompt.rsplit('\n',1)[-1]);schema=kwargs['schema'];calls.append((model,schema,prompt));report({'generated_tokens':10,'tokens_per_second':50})
        if schema==m.ADS:
            if isinstance(data,list):return {'ranges':[interval(3,4,kind='ad',confidence='high')]}
            return {'ranges':[]}
        if schema==m.SUMMARY:return {'summary':'A talk with multiple stories','category':'Comedy','format':'Talk','tone':'Funny','language':'Hinglish','structure':'Chapters','entities':['Bhoot']}
        if schema==m.TOPICS:
            if 'source' in data:
                a,b=m.ref(data['source'][0]['id']),m.ref(data['source'][-1]['id']);return {'chapters':[chapter(a,b)]}
            return {'chapters':data['chapters']}
        if 'chapters' in data:
            results=[]
            for pack in data['chapters']:
                a,b=m.ref(pack['source'][0]['id']),m.ref(pack['source'][-1]['id']);results.extend([clip(a,b),clip(a,min(a+1,b),70,confidence='low',standalone=False)])
            return {'clips':results}
        a,b=m.ref(data['source'][0]['id']),m.ref(data['source'][-1]['id']);return {'clips':[clip(a,b)]}
    return ask

def run(tmp_path,ask,**kwargs):
    return m.run(caps(),120,'Title','',8,120,ask=ask,check=lambda:None,progress=lambda *a:None,warn=lambda s:None,cache_dir=tmp_path,manage=False,**kwargs)

def test_specialized_roles_exclusion_dedup_and_cache(tmp_path):
    calls=[];r=run(tmp_path,fake(calls));assert r['failed_batches']==0
    assert {x[0] for x in calls}==set(REQUIRED_MODELS)
    assert len(r['clips'])==2
    assert all(c.end<=30 or c.start>=50 for c in r['clips'])
    assert all(not c.quality_review['review_required'] for c in r['clips'])
    assert r['profile']['excluded_ranges']==[{'first_id':3,'last_id':4,'kind':'ad'}]
    count=len(calls);r2=run(tmp_path,fake(calls));assert len(calls)==count and all(x['cached'] for x in r2['profile']['worker_metrics'])
    roles={**DEFAULT_ROLES,'editor':ADVANCED_MODEL};r3=run(tmp_path,fake(calls),roles=roles)
    assert all(x[0]==ADVANCED_MODEL for x in calls[count:]);assert len(r3['clips'])==2
    assert caps()[3]['text'].startswith('Part 3')

def test_invalid_range_retry_and_no_forced_candidates(tmp_path):
    calls=[];base=fake(calls)
    def ask(model,prompt,check,report,**kwargs):
        if kwargs['schema']==m.EDITOR:return {'clips':[clip(0,11)]} if 'chapters' in json.loads(prompt.rsplit('\n',1)[-1]) else {'clips':[]}
        return base(model,prompt,check,report,**kwargs)
    r=run(tmp_path,ask);assert r['failed_batches']>0 and not r['clips'];assert any(x['status']=='no suitable clip / review' for x in r['coverage'])

def test_sequential_unload_and_partial_checkpoint(tmp_path):
    calls=[];released=[];snapshots=[]
    with patch.object(am,'release_ollama') as release,patch.object(ai_first,'device_info',return_value='GPU 100%'):
        r=m.run(caps(),120,'Title','',8,120,ask=fake(calls),check=lambda:None,progress=lambda *a:None,warn=lambda s:None,cache_dir=tmp_path,manage=True,installed=REQUIRED_MODELS,digests={},unload=lambda name,**kw:released.append(name),checkpoint=lambda value:snapshots.append((len(value['clips']),len(value['proposals']))))
    assert released==list(REQUIRED_MODELS);assert release.call_count==1
    assert any(x[0]>0 for x in snapshots[:-1]);assert len(r['clips'])==2

def test_worker_settings_migration():
    cfg=DeveloperSettings.model_validate({'model':'hinglish-apex'});assert cfg.worker_roles()==DEFAULT_ROLES and not cfg.advanced_fallback
    assert m.complete_partition([chapter(0,1),chapter(2,3)],0,3)
    assert not m.complete_partition([chapter(0,1),chapter(3,3)],0,3)

def test_tiny_proposal_expands_to_chapter_without_high_confidence(tmp_path):
    calls=[];base=fake(calls)
    def ask(model,prompt,check,report,**kw):
        if kw['schema']==m.EDITOR:
            data=json.loads(prompt.rsplit('\n',1)[-1]);a=m.ref(data['chapters'][0]['source'][0]['id']) if 'chapters' in data else m.ref(data['source'][0]['id']);return {'clips':[clip(a,a)]}
        return base(model,prompt,check,report,**kw)
    # 10 seconds per segment, 18 second min, so full semantic chapter is preserved.
    r=m.run(caps(),120,'Title','',18,120,ask=ask,check=lambda:None,progress=lambda *a:None,warn=lambda s:None,cache_dir=tmp_path,manage=False)
    assert r['clips'];assert all(c.quality_review['review_required'] for c in r['clips']);assert any('context_expansion' in p for p in r['proposals'])
