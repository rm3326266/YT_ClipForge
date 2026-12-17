"""Transcript-first topic map and candidate discovery; no heuristic fallback."""
from __future__ import annotations
import hashlib, json, os, time, urllib.request, uuid
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
from pathlib import Path
from app.intelligence import DEFAULT_PROMPT, segments_for, clip_from_range
from app.config import DATA_DIR


def request(model,prompt,check,telemetry,*,images=None,schema=None,attempt=0,context=4096,output=1200,keep_alive=None):
    """Read incremental Ollama output, retaining real token metrics when available."""
    body={'model':model,'prompt':prompt,'format':schema or {'type':'object','properties':{'observations':{'type':'string'}},'required':['observations']},'stream':True,'options':{'temperature':0.1 if not attempt else 0,'num_ctx':context,'num_predict':min(2400,output+400*attempt if output!=1200 else output+600*attempt)}}
    if model.startswith(('qwen3.5:','qwen3:')) and 'instruct-2507' not in model:body['think']=False
    if keep_alive is not None:body['keep_alive']=keep_alive
    if images: body['images']=images
    req=urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    parts=[]; started=time.monotonic(); final=None; size=0; last=started; tokens=0
    with OPENER.open(req,timeout=120) as response:
        for line in response:
            check()
            if time.monotonic()-started>300: raise TimeoutError('Ollama batch exceeded 300 seconds')
            item=json.loads(line); part=item.get('response',''); size+=len(part)
            if size>100000: raise ValueError('Oversized model response')
            parts.append(part)
            if part: tokens+=1
            now=time.monotonic()
            if now-last>=2:
                telemetry({'stream_chunks':tokens,'stream_elapsed':round(now-started,1)}); last=now
            if item.get('error'): raise RuntimeError(str(item['error']))
            if item.get('done'): final=item; break
    if not final: raise ValueError('Incomplete model response')
    if final.get('done_reason')=='length':raise ValueError('Model output exceeded token budget')
    count=final.get('eval_count',0); ns=final.get('eval_duration',0)
    telemetry({'tokens_per_second':round(count*1e9/ns,2) if ns and count else None,'generated_tokens':count,'prompt_tokens':final.get('prompt_eval_count'),'load_seconds':round(final.get('load_duration',0)/1e9,3)})
    result=json.loads(''.join(parts))
    if not isinstance(result,dict): raise ValueError('Expected JSON object')
    if schema and not schema_valid(result,schema):raise ValueError('Response did not satisfy schema')
    return result


def schema_valid(value,schema):
    import re
    if 'anyOf' in schema:return any(schema_valid(value,s) for s in schema['anyOf'])
    typ=schema.get('type')
    if typ=='object':
        if not isinstance(value,dict):return False
        props=schema.get('properties',{})
        return all(k in value for k in schema.get('required',[])) and (schema.get('additionalProperties',True) or not (set(value)-set(props))) and all(schema_valid(value[k],v) for k,v in props.items() if k in value)
    if typ=='array':return isinstance(value,list) and all(schema_valid(v,schema['items']) for v in value)
    if typ=='string':return isinstance(value,str) and ('pattern' not in schema or re.fullmatch(schema['pattern'],value) is not None) and ('enum' not in schema or value in schema['enum'])
    if typ=='integer':return type(value) is int and schema.get('minimum',value)<=value<=schema.get('maximum',value)
    if typ=='boolean':return type(value) is bool
    if typ=='null':return value is None
    return False


def device_info(model):
    try:
        with OPENER.open('http://127.0.0.1:11434/api/ps',timeout=3) as r: rows=json.load(r).get('models',[])
        row=next((x for x in rows if x.get('name')==model or x.get('model')==model),None)
        if not row: return 'Ollama · device not yet reported'
        total=row.get('size',0); gpu=row.get('size_vram',0)
        return f'Ollama · {gpu/1024**2:.0f} MiB VRAM · {gpu/total:.0%} GPU allocation' if total and gpu else 'Ollama · CPU (no VRAM reported)'
    except Exception: return 'Ollama · device not reported'


def batches(rows,chars=4200,overlap=6):
    i=0
    while i<len(rows):
        j=i; size=0
        while j<len(rows) and j-i<48 and (j==i or size+len(rows[j]['text'])+70<=chars):
            size+=len(rows[j]['text'])+70; j+=1
        yield rows[i:j]
        if j==len(rows): break
        i=max(i+1,j-overlap)


def payload(rows):
    return json.dumps([{'id':s['id'],'text':s['text'],'start':s['start'],'end':s['end']} for s in rows],ensure_ascii=False)


def legacy_analyze(captions,duration,title,model,custom_prompt,min_duration,max_duration,*,check=lambda:None,progress=lambda *a:None,warn=lambda s:None,ask=request,cache_dir=None,visual=None,quality=None,refresh=False):
    rows=segments_for(captions,duration)
    if not rows: return {'category':'No speech','topics':[],'clips':[],'failed_batches':0}
    cache_dir=Path(cache_dir or DATA_DIR/'ai-first-cache'); cache_dir.mkdir(parents=True,exist_ok=True)
    failed=0; metrics={}; device='Ollama · device not yet reported'; last_rate=None
    def call(prompt,stage,i,total):
        nonlocal failed,device,last_rate
        metrics.clear();
        if last_rate is not None: metrics['last_tokens_per_second']=last_rate
        check(); progress(stage,i-1,total,device,metrics)
        from app.story_intelligence import PROFILE_FORMAT,TOPIC_FORMAT,CLIP_FORMAT,REVIEW_FORMAT,ref
        expected={'Identifying video type':'category','Mapping topics':'topics','Reconciling story map':'topics','Discovering stories and clips':'clips','Recovering candidates':'clips','Evaluating clips':'review'}[stage]
        schema={'category':PROFILE_FORMAT,'topics':TOPIC_FORMAT,'clips':CLIP_FORMAT,'review':REVIEW_FORMAT}[expected]
        try:
            source=json.loads(prompt.rsplit('\n',1)[-1]);allowed={ref(x.get('id')) for x in source if isinstance(x,dict)}
            allowed.discard(None)
        except (ValueError,TypeError):allowed=set()
        def valid(v):
            if not isinstance(v,dict) or not isinstance(v.get(expected),str if expected=='category' else dict if expected=='review' else list):return False
            if expected=='category' and v['category'].strip().lower() in {'genre','category',''}:return False
            if expected in ('topics','clips') and any(not isinstance(x,dict) for x in v[expected]):return False
            if expected=='review':
                r=v['review']
                return all(type(r.get(k)) is int and 0<=r[k]<=100 for k in ('hook','context','completeness','payoff','value')) and type(r.get('standalone')) is bool and type(r.get('exclude')) is bool
            return True
        def cacheable(v):
            if not valid(v):return False
            if expected=='clips' and any(ref(x.get('first_id')) is not None and ref(x.get('last_id')) is not None and 0<=ref(x['first_id'])<=ref(x['last_id'])<len(rows) and not min_duration<=rows[ref(x['last_id'])]['end']-rows[ref(x['first_id'])]['start']<=max_duration for x in v[expected]):return False
            if expected in ('clips','topics'):
                return bool(v[expected]) and all(ref(x.get('first_id')) is not None and ref(x.get('last_id')) is not None and ref(x['first_id'])<=ref(x['last_id']) and (not allowed or ref(x['first_id']) in allowed and ref(x['last_id']) in allowed) for x in v[expected])
            if expected=='review':return any(v['review'][k] for k in ('hook','context','completeness','payoff','value'))
            return True
        key=hashlib.sha256(json.dumps(['v4.3.3',model,prompt],ensure_ascii=False).encode()).hexdigest(); p=cache_dir/f'{key}.json'
        try:
            if refresh:raise ValueError('Explicit reanalysis bypasses cache')
            saved=json.loads(p.read_text(encoding='utf-8')); value=saved.get('response',saved) if isinstance(saved,dict) else saved
            if cacheable(value):
                if isinstance(saved.get('metrics'),dict):
                    metrics.update(saved['metrics']); last_rate=metrics.get('tokens_per_second',last_rate)
                progress(stage,i,total,'Cached AI response',{}); return value
        except (OSError,ValueError): pass
        for attempt in range(3):
            try:
                def report(m):
                    nonlocal device,last_rate
                    if m.get('stream_chunks') and not metrics.get('stream_chunks'): device=device_info(model)
                    metrics.update(m)
                    if m.get('tokens_per_second') is not None: last_rate=m['tokens_per_second']
                    progress(stage,i-1,total,device,metrics)
                # Keep the source JSON unchanged, but simplify instructions on retry.
                text=prompt
                if attempt:
                    head,sep,data=prompt.rpartition('\n')
                    if sep:
                        # Preserve context and task, reduce repeated boilerplate and output verbosity.
                        text='Return concise JSON only. Use short titles and reasons; do not enumerate individual sentences. '+head+'\n'+data
                value=ask(model,text,check,report,schema=schema,attempt=attempt) if ask is request else ask(model,text,check,report)
                check()
                if not valid(value): raise ValueError('Missing expected model response field')
                tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
                try:
                    if cacheable(value):
                        tmp.write_text(json.dumps({'response':value,'metrics':{'tokens_per_second':metrics.get('tokens_per_second')}},ensure_ascii=False),encoding='utf-8'); os.replace(tmp,p)
                finally: tmp.unlink(missing_ok=True)
                device=device_info(model); progress(stage,i,total,device,metrics); return value
            except Exception as exc:
                check()
                from app.diagnostic_report import redact
                detail=redact(str(exc))[:240]
                if attempt<2: warn(f'{stage} batch {i}/{total}: retrying ({type(exc).__name__}: {detail})')
                else: failed+=1; warn(f'{stage} batch {i}/{total} failed: {type(exc).__name__}: {detail}; successful batches retained')
        progress(stage,i,total,device,metrics); return {}
    from app.story_intelligence import discover_stories
    result=discover_stories(rows,title,custom_prompt,min_duration,max_duration,call=call,check=check,progress=progress,warn=warn,visual=visual,quality=quality,rate=lambda:last_rate)
    result['failed_batches']=failed
    return result


def analyze(captions,duration,title,model,custom_prompt,min_duration,max_duration,*,check=lambda:None,progress=lambda *a:None,warn=lambda s:None,ask=request,cache_dir=None,visual=None,quality=None,refresh=False,checkpoint=None,roles=None,advanced=False):
    from app.worker_models import EDITOR_MODEL
    if model!=EDITOR_MODEL and roles is None:
        return legacy_analyze(captions,duration,title,model,custom_prompt,min_duration,max_duration,check=check,progress=progress,warn=warn,ask=ask,cache_dir=cache_dir,visual=visual,quality=quality,refresh=refresh)
    from app.modular_ai import run
    return run(captions,duration,title,custom_prompt,min_duration,max_duration,check=check,progress=progress,warn=warn,ask=ask,cache_dir=cache_dir,visual=visual,quality=quality,refresh=refresh,roles=roles,advanced=advanced,checkpoint=checkpoint,manage=ask is request)
