"""Model download metadata and child-process telemetry. No credentials in JSON events.

Bytes are model payload, not OS/network wire bytes. Estimates may include partial
files until the provider reports its resume offset. Never delete partial caches.
"""
from __future__ import annotations
import fnmatch, inspect, json, os, sys, time, urllib.request
from pathlib import Path

PREFIX='CF_TRANSFER '
PATTERNS=('config.json','preprocessor_config.json','model.bin','tokenizer.json','vocabulary.*')


def cancelled():
    p=os.environ.get('CF_CANCEL_FILE')
    if p and Path(p).exists():raise InterruptedError('Download paused at checkpoint; cached files retained.')


def emit(**data):
    print(PREFIX+json.dumps(data,separators=(',',':')),flush=True)


def hf_manifest(repo,local_dir=None,token=None,force=False):
    from huggingface_hub import HfApi, try_to_load_from_cache
    info=HfApi().model_info(repo,files_metadata=True,token=token,timeout=12)
    files=[]
    for f in info.siblings or []:
        name=f.rfilename
        if local_dir is None and not any(fnmatch.fnmatch(name,p) for p in PATTERNS):continue
        size=f.size if isinstance(f.size,int) and f.size>=0 else None
        path=Path(local_dir)/name if local_dir else try_to_load_from_cache(repo,name,revision=info.sha)
        try:cached=not force and size is not None and isinstance(path,(str,Path)) and Path(path).is_file() and Path(path).stat().st_size==size
        except OSError:cached=False
        files.append((name,size,cached))
    if not files:raise RuntimeError('Model repository returned no matching files.')
    return info.sha,files


def hf_estimate(repo,local_dir=None,token=None):
    _,files=hf_manifest(repo,local_dir,token)
    sizes=[s for _,s,_ in files]; total=sum(sizes) if all(s is not None for s in sizes) else None
    remaining=sum(s for _,s,c in files if not c) if all(s is not None for s in sizes) else None
    return dict(total_bytes=total,remaining_bytes=remaining,files_total=len(files),files_done=sum(c for _,_,c in files),note='Upper estimate; partial cache may reduce transfer.')


def qwen_estimate(model=None):
    # Registry manifest describes payload layers, not network overhead. Local
    # server may use a different model directory; do not assume partial bytes.
    from app.worker_models import EDITOR_MODEL, AI_MODELS
    model=model or EDITOR_MODEL
    if model not in AI_MODELS:raise ValueError('Unsupported model')
    family,tag=model.split(':',1)
    url=f'https://registry.ollama.ai/v2/library/{family}/manifests/{tag}'
    req=urllib.request.Request(url,headers={'Accept':'application/vnd.docker.distribution.manifest.v2+json'})
    with urllib.request.urlopen(req,timeout=8) as r:d=json.loads(r.read(2_000_000))
    layers=[d['config'],*d['layers']]; sizes={x['digest']:int(x['size']) for x in layers}
    root=Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama'/'models')/'blobs'
    cached=0; done=0
    for digest,size in sizes.items():
        p=root/digest.replace(':','-')
        if p.is_file() and p.stat().st_size==size:cached+=size;done+=1
    total=sum(sizes.values())
    return dict(total_bytes=total,remaining_bytes=total-cached,files_total=len(sizes),files_done=done,note='Registry estimate; Ollama may reuse additional cached layers.')


def hf_transfer(repo,force=False,local_dir=None,repair_plan=None):
    from huggingface_hub import hf_hub_download
    from tqdm.auto import tqdm
    token=os.environ.get('HF_TOKEN') or None
    if repair_plan is None:
        revision,files=hf_manifest(repo,local_dir,token,force)
        selective={}
    else:
        revision=repair_plan["revision"]
        files=[(f["name"],f["size"],False) for f in repair_plan["files"]]
        selective={f["name"]:f.get("force",False) for f in repair_plan["files"]}
    known=all(s is not None for _,s,_ in files)
    total=sum(s for _,s,_ in files) if known else None
    done_bytes=0; transferred=0; done_files=0; started=time.monotonic(); last=0
    current_bytes=0; current_size=None
    def report(force_report=False):
        nonlocal last
        now=time.monotonic()
        if not force_report and now-last<.45:return
        last=now; available=done_bytes+current_bytes
        emit(total_bytes=total,available_bytes=available,transferred_bytes=transferred if supports else None,
             remaining_bytes=max(0,total-available) if total is not None else None,
             files_done=done_files,files_total=len(files),elapsed=now-started,phase='downloading')
    supports='tqdm_class' in inspect.signature(hf_hub_download).parameters
    report(True)
    for name,size,cached in files:
        cancelled();current_bytes=0;current_size=size
        class Progress(tqdm):
            def __init__(self,*args,**kwargs):
                nonlocal current_bytes
                kwargs.pop('name',None);kwargs['disable']=False
                super().__init__(*args,**kwargs)
                current_bytes=int(self.n or 0);report(True)
            def update(self,n=1):
                nonlocal transferred,current_bytes
                # HF writes the previous chunk before requesting the next one.
                # Raising here unwinds the temporary-file context and flushes it.
                try:cancelled()
                except InterruptedError:
                    report(True);raise
                super().update(n);current_bytes=max(0,current_bytes+int(n));transferred+=max(0,int(n));report()
        opts=dict(repo_id=repo,filename=name,revision=revision,local_dir=local_dir,token=token,force_download=force or selective.get(name,False))
        if supports:opts['tqdm_class']=Progress
        path=hf_hub_download(**opts)
        actual=Path(path).stat().st_size
        if size is not None and actual!=size:
            raise RuntimeError(f"Model file size verification failed: {name} ({actual} / {size} bytes). Retry the download.")
        # When a provider/library lacks byte callbacks do not invent wire bytes.
        done_bytes+=actual;current_bytes=0;done_files+=1;report(True);cancelled()
    emit(total_bytes=total,available_bytes=done_bytes,remaining_bytes=0,transferred_bytes=transferred if supports else None,files_done=done_files,files_total=len(files),elapsed=time.monotonic()-started,phase='verifying')


def ollama_transfer(model):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request('http://127.0.0.1:11434/api/pull',data=json.dumps({'model':model,'stream':True}).encode(),headers={'Content-Type':'application/json'})
    try:
        plan=qwen_estimate(model);expected=plan['total_bytes'];expected_files=plan['files_total']
    except Exception:expected=None;expected_files=None
    layers={};transferred=0;started=time.monotonic();seen_success=False
    with op.open(req,timeout=180) as stream:
        for line in stream:
            cancelled();d=json.loads(line)
            if d.get('error'):raise RuntimeError(d['error'])
            digest=d.get('digest');status=d.get('status','')
            if digest and isinstance(d.get('total'),int) and isinstance(d.get('completed'),int):
                completed=min(d['total'],max(0,d['completed']));prev=layers.get(digest)
                # First observation may contain pre-existing partial bytes.
                if prev:transferred+=max(0,completed-prev[0])
                layers[digest]=(completed,d['total'])
                available=sum(x[0] for x in layers.values());known_total=expected if expected and expected>=sum(x[1] for x in layers.values()) else None
                emit(total_bytes=known_total,available_bytes=available,remaining_bytes=max(0,known_total-available) if known_total else None,transferred_bytes=transferred,files_done=sum(a>=b for a,b in layers.values()),files_total=expected_files,elapsed=time.monotonic()-started,phase='downloading')
            elif status:emit(phase=status,elapsed=time.monotonic()-started)
            if status=='success':seen_success=True;break
    if not seen_success:raise RuntimeError('Ollama pull ended before success')
    emit(phase='verifying',remaining_bytes=0,available_bytes=expected if expected is not None else sum(x[0] for x in layers.values()) if layers else None,total_bytes=expected,files_done=expected_files if expected_files is not None else sum(a>=b for a,b in layers.values()),files_total=expected_files,transferred_bytes=transferred if layers else None,elapsed=time.monotonic()-started)


def main():
    try:
        mode=sys.argv[1]
        if mode=='hf':hf_transfer(sys.argv[2],sys.argv[3]=='1',sys.argv[4] if len(sys.argv)>4 else None)
        elif mode=='hf-repair':
            plan=json.loads(Path(sys.argv[3]).read_text(encoding='utf-8'))
            hf_transfer(sys.argv[2],local_dir=sys.argv[4] if len(sys.argv)>4 else None,repair_plan=plan)
        elif mode=='ollama':ollama_transfer(sys.argv[2])
        else:raise ValueError('Unsupported transfer')
    except InterruptedError as exc:
        print(str(exc),flush=True);raise SystemExit(130)

if __name__=='__main__':main()
