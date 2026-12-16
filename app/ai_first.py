"""Transcript-first topic map and candidate discovery; no heuristic fallback."""
from __future__ import annotations
import hashlib, json, os, time, urllib.request, uuid
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
from pathlib import Path
from app.intelligence import DEFAULT_PROMPT, segments_for, clip_from_range
from app.config import DATA_DIR


def request(model,prompt,check,telemetry,*,images=None):
    """Read incremental Ollama output, retaining real token metrics when available."""
    body={'model':model,'prompt':prompt,'format':'json','stream':True,'options':{'temperature':0.1,'num_ctx':4096,'num_predict':1200}}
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
    count=final.get('eval_count',0); ns=final.get('eval_duration',0)
    telemetry({'tokens_per_second':round(count*1e9/ns,2) if ns and count else None,'generated_tokens':count})
    result=json.loads(''.join(parts))
    if not isinstance(result,dict): raise ValueError('Expected JSON object')
    return result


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


def analyze(captions,duration,title,model,custom_prompt,min_duration,max_duration,*,check=lambda:None,progress=lambda *a:None,warn=lambda s:None,ask=request,cache_dir=None,visual=None,quality=None):
    rows=segments_for(captions,duration)
    if not rows: return {'category':'No speech','topics':[],'clips':[],'failed_batches':0}
    cache_dir=Path(cache_dir or DATA_DIR/'ai-first-cache'); cache_dir.mkdir(parents=True,exist_ok=True)
    failed=0; metrics={}; device='Ollama · device not yet reported'; last_rate=None
    def call(prompt,stage,i,total):
        nonlocal failed,device,last_rate
        metrics.clear();
        if last_rate is not None: metrics['last_tokens_per_second']=last_rate
        check(); progress(stage,i-1,total,device,metrics)
        expected={'Identifying video type':'category','Mapping topics':'topics','Reconciling story map':'topics','Discovering stories and clips':'clips','Recovering candidates':'clips','Evaluating clips':'review'}[stage]
        def valid(v):
            if not isinstance(v,dict) or not isinstance(v.get(expected),str if expected=='category' else dict if expected=='review' else list):return False
            if expected=='review':
                r=v['review']
                return all(type(r.get(k)) is int and 0<=r[k]<=100 for k in ('hook','context','completeness','payoff','value')) and type(r.get('standalone')) is bool and type(r.get('exclude')) is bool
            return True
        key=hashlib.sha256(json.dumps(['v4.3.2',model,prompt],ensure_ascii=False).encode()).hexdigest(); p=cache_dir/f'{key}.json'
        try:
            saved=json.loads(p.read_text(encoding='utf-8')); value=saved.get('response',saved) if isinstance(saved,dict) else saved
            if valid(value):
                if isinstance(saved.get('metrics'),dict):
                    metrics.update(saved['metrics']); last_rate=metrics.get('tokens_per_second',last_rate)
                progress(stage,i,total,'Cached AI response',{}); return value
        except (OSError,ValueError): pass
        for attempt in range(2):
            try:
                def report(m):
                    nonlocal device,last_rate
                    if m.get('stream_chunks') and not metrics.get('stream_chunks'): device=device_info(model)
                    metrics.update(m)
                    if m.get('tokens_per_second') is not None: last_rate=m['tokens_per_second']
                    progress(stage,i-1,total,device,metrics)
                value=ask(model,prompt,check,report); check()
                if not valid(value): raise ValueError('Missing expected model response field')
                tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
                try: tmp.write_text(json.dumps({'response':value,'metrics':{'tokens_per_second':metrics.get('tokens_per_second')}},ensure_ascii=False),encoding='utf-8'); os.replace(tmp,p)
                finally: tmp.unlink(missing_ok=True)
                device=device_info(model); progress(stage,i,total,device,metrics); return value
            except Exception as exc:
                check()
                if attempt==0: warn(f'{stage} batch {i}/{total}: retrying ({type(exc).__name__})')
                else: failed+=1; warn(f'{stage} batch {i}/{total} failed: {type(exc).__name__}; successful batches retained')
        progress(stage,i,total,device,metrics); return {}
    from app.story_intelligence import discover_stories
    result=discover_stories(rows,title,custom_prompt,min_duration,max_duration,call=call,check=check,progress=progress,warn=warn,visual=visual,quality=quality,rate=lambda:last_rate)
    result['failed_batches']=failed
    return result
