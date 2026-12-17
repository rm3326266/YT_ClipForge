"""Read-only integrity checks and targeted repair plans. No automatic cache deletion."""
from __future__ import annotations
import hashlib, json, os, re, uuid
from pathlib import Path
from app import advanced_models as am, transcriber as tr
from app.dev_settings import MODEL_REPOS
from app.download_telemetry import PATTERNS
import fnmatch


def digest(path, algorithm='sha256', git_blob=False):
    h=hashlib.new(algorithm)
    if git_blob:h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def file_ok(path, size, sha=None, blob=None):
    try:
        if not path.is_file() or path.stat().st_size==0 or (size is not None and path.stat().st_size!=size):return False
        if sha and digest(path)!=sha:return False
        if not sha and blob and len(blob)==40 and digest(path,'sha1',True)!=blob:return False
        if path.suffix=='.json':json.loads(path.read_text(encoding='utf-8'))
        return True
    except (OSError,ValueError):return False


def hf_plan(name, token=None):
    from huggingface_hub import HfApi, try_to_load_from_cache
    speaker=name==am.SPEAKER
    repo=am.REPO if speaker else MODEL_REPOS[name]
    local=am.speaker_dir() if speaker else None
    if speaker and os.getenv('CLIPFORGE_DIARIZATION_MODEL','').strip():
        raise RuntimeError('Externally configured speaker models are not modified by ClipForge cache repair.')
    # Prefer the exact installed CT2 revision, not an unrelated new upstream revision.
    revision=None
    if not speaker:
        try:
            path=Path(tr.cached_model_path(name))
            if path.parent.name=='snapshots':revision=path.name
        except Exception:pass
    info=HfApi().model_info(repo,revision=revision,files_metadata=True,token=token,timeout=15)
    bad=[];total=0;unknown=False;checked=0
    for f in info.siblings or []:
        filename=f.rfilename
        if not speaker and not any(fnmatch.fnmatch(filename,p) for p in PATTERNS):continue
        checked+=1
        size=f.size if isinstance(f.size,int) else None
        raw=local/filename if speaker else try_to_load_from_cache(repo,filename,revision=info.sha)
        path=Path(raw) if isinstance(raw,(str,Path)) else None
        lfs=getattr(f,'lfs',None); sha=getattr(lfs,'sha256',None) if lfs else None
        if not path or not file_ok(path,size,sha,getattr(f,'blob_id',None)):
            # Only existing damaged files require force_download; missing files resume.
            bad.append(dict(name=filename,size=size,force=bool(path and path.is_file())))
            if size is None:unknown=True
            else:total+=size
    if not checked:raise RuntimeError('No model files returned for verification.')
    return dict(model=name,revision=info.sha,files=bad,checked=checked,remaining_bytes=None if unknown else total,healthy=not bad)


def qwen_plan(model=None):
    model=model or am.OLLAMA
    if model not in am.AI_MODELS:raise ValueError('Unsupported model')
    family,tag=model.split(':',1)
    root=Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama'/'models')
    manifest=root/'manifests'/'registry.ollama.ai'/'library'/family/tag
    try:
        d=json.loads(manifest.read_text(encoding='utf-8'));layers=[d['config'],*d['layers']]
    except (OSError,ValueError,KeyError,TypeError):
        # Service may run under a different account; do not claim a full integrity check.
        if any(x.get('name',x.get('model'))==model for x in am.ollama_tags() or []):
            am.request('/api/show',{'model':model},timeout=10)
            return dict(model=model,healthy=None,files=[],remaining_bytes=None,checked=0,note='Ollama reports model available; local blob store not accessible for checksum verification.')
        return dict(model=model,healthy=False,files=[{'name':'manifest','size':None}],remaining_bytes=None,checked=0)
    bad=[]
    for layer in layers:
        sha=layer['digest'];size=int(layer['size'])
        if not re.fullmatch(r'sha256:[0-9a-f]{64}',sha):raise RuntimeError('Invalid Ollama manifest digest')
        path=root/'blobs'/sha.replace(':','-')
        if not file_ok(path,size,sha[7:]):bad.append(dict(name=sha,size=size,force=path.is_file()))
    return dict(model=model,healthy=not bad,files=bad,remaining_bytes=sum(x['size'] for x in bad),checked=len(layers))


def plan(name,token=None):
    return qwen_plan(name) if name in am.AI_MODELS else hf_plan(name,token)


def quarantine_qwen(plan):
    root=Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama'/'models')/'blobs'
    for f in plan['files']:
        sha=f['name']
        if not f.get('force'):continue
        if not re.fullmatch(r'sha256:[0-9a-f]{64}',sha):raise RuntimeError('Invalid Ollama blob digest')
        path=root/sha.replace(':','-')
        if path.is_file() and not file_ok(path,f['size'],sha[7:]):
            path.rename(path.with_name(path.name+'.clipforge-damaged-'+uuid.uuid4().hex))
