"""Explicit local model maintenance. No shell, arbitrary package or model inputs."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
from app.config import DATA_DIR, BASE_DIR
from app.process_utils import quiet_process_options
from app.dev_settings import log

OLLAMA='qwen2.5:3b'
SPEAKER='community-1'
REPO='pyannote/speaker-diarization-community-1'
MODELS_DIR=DATA_DIR/'models'
API='http://127.0.0.1:11434'
# Do not let system proxy settings redirect local model requests.
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def speaker_dir(): return MODELS_DIR/SPEAKER

def speaker_python():
    return MODELS_DIR/'speaker-env'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def speaker_ready_path(path):
    p=Path(path)
    return (p/'config.yaml').is_file() and all(any(f.is_file() and f.stat().st_size>0 for f in (p/name).glob('*')) for name in ('embedding','segmentation','plda'))

def speaker_path():
    external=os.getenv('CLIPFORGE_DIARIZATION_MODEL','').strip()
    if external: return external if Path(external).exists() else ''
    return str(speaker_dir()) if speaker_ready_path(speaker_dir()) and speaker_python().is_file() and (MODELS_DIR/'speaker-runtime.ok').is_file() and (MODELS_DIR/'speaker-weights.ok').is_file() else ''

def request(endpoint,body=None,timeout=3):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(API+endpoint,data=data,headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=timeout) as r: return json.loads(r.read(4_000_000))

def ollama_tags():
    try: return request('/api/tags').get('models',[])
    except Exception: return None

def ollama_model():
    external=os.getenv('CLIPFORGE_OLLAMA_MODEL','').strip()
    if external: return external
    # Persistent marker is written after successful pull, not on merely detecting a service.
    return OLLAMA if (MODELS_DIR/'ollama-model.ok').is_file() else ''

def ollama_exe():
    exe=shutil.which('ollama')
    if exe:return exe
    if os.name=='nt' and os.getenv('LOCALAPPDATA'):
        p=Path(os.environ['LOCALAPPDATA'])/'Programs'/'Ollama'/'ollama.exe'
        if p.is_file():return str(p)
    return None

def inventory():
    tags=ollama_tags(); exe=ollama_exe(); installed=any(x.get('name',x.get('model'))==OLLAMA for x in tags or [])
    runtime=speaker_python().is_file() and (MODELS_DIR/'speaker-runtime.ok').is_file()
    return [dict(model=OLLAMA,kind='ollama',installed=installed,runtime=tags is not None or bool(exe),online=tags is not None,install_supported=os.name=='nt' and bool(shutil.which('winget')),detail='Local AI discovery / semantic review · '+('service running' if tags is not None else 'service stopped or unavailable')),
            dict(model=SPEAKER,kind='speaker',installed=bool(speaker_path()),runtime=runtime,install_supported=True,detail='Speaker diarization · isolated CPU Python environment')]

def ensure_ollama(run,update,repair=False):
    exe=ollama_exe(); online=ollama_tags() is not None
    if repair or not (exe or online):
        if os.name!='nt' or not shutil.which('winget'): raise RuntimeError('Ollama installation/repair needs Windows App Installer (winget). If already installed, start Ollama and refresh.')
        update(stage='Installing / repairing Ollama via Windows Package Manager')
        cmd=['winget','install','--id','Ollama.Ollama','--exact','--source','winget','--accept-package-agreements','--accept-source-agreements','--silent']
        if repair:cmd.append('--force')
        run(cmd,1800,'Ollama installer')
        exe=ollama_exe()
    if ollama_tags() is not None:return
    if not exe:raise RuntimeError('Ollama installed but executable not found; restart ClipForge and retry.')
    update(stage='Starting local Ollama service')
    # Ollama is a separate service, not a ClipForge child model worker.
    subprocess.Popen([exe,'serve'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env={**os.environ,'OLLAMA_HOST':'127.0.0.1:11434'},**quiet_process_options())
    for _ in range(30):
        if ollama_tags() is not None:return
        time.sleep(1)
    raise RuntimeError('Ollama service did not become ready; check the Ollama application and retry.')

def install_speaker(run,update,repair=False):
    MODELS_DIR.mkdir(parents=True,exist_ok=True)
    marker=MODELS_DIR/'speaker-runtime.ok'
    if not repair and marker.is_file() and speaker_python().is_file():return
    marker.unlink(missing_ok=True)
    if not speaker_python().is_file():
        update(stage='Creating isolated speaker-model environment')
        run([sys.executable,'-m','venv',str(MODELS_DIR/'speaker-env')],300,'Speaker setup')
    update(stage='Installing speaker-model dependencies (CPU; see live logs)')
    py=str(speaker_python()); cmd=[py,'-m','pip','install','--disable-pip-version-check']
    if repair:cmd.append('--force-reinstall')
    run(cmd+['--index-url','https://download.pytorch.org/whl/cpu','torch','torchaudio'],1800,'Speaker CPU runtime')
    # pyannote may require torchcodec; keep all changes outside the main Whisper environment.
    if repair:run(cmd+['--no-deps','pyannote.audio>=4.0,<5'],1800,'Speaker package repair')
    run([py,'-m','pip','install','--disable-pip-version-check','-r',str(BASE_DIR/'requirements-diarization.txt')],1800,'Speaker dependencies')
    run([py,'-m','pip','check'],120,'Speaker dependencies')
    run([py,'-c','from pyannote.audio import Pipeline; print("pyannote import OK")'],180,'Speaker runtime test')
    marker.write_text('ok',encoding='utf-8')

def download_speaker(run,update,token='',force=False):
    MODELS_DIR.mkdir(parents=True,exist_ok=True)
    (MODELS_DIR/'speaker-weights.ok').unlink(missing_ok=True)
    update(stage='Downloading Community-1 weights · see live logs')
    script='from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],local_dir=sys.argv[2],force_download=sys.argv[3]=="1"); print("Model transfer complete")'
    env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
    if token:env['HF_TOKEN']=token
    run([sys.executable,'-u','-c',script,REPO,str(speaker_dir()),str(int(force))],3600,'Speaker download',env=env,cancellable=True)
    if not speaker_ready_path(speaker_dir()):raise RuntimeError('Incomplete speaker model; accept the model terms on Hugging Face and retry with a read token.')
    (MODELS_DIR/'speaker-weights.ok').write_text('ok',encoding='utf-8')

def pull_ollama(run,update):
    update(stage='Downloading / refreshing Qwen2.5 3B · see live logs')
    # Pull through the local API when no CLI is on PATH, stream progress in a child for cancellation.
    script='''import json,urllib.request,sys
op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
r=urllib.request.Request("http://127.0.0.1:11434/api/pull",data=json.dumps({"model":sys.argv[1],"stream":True}).encode(),headers={"Content-Type":"application/json"})
with op.open(r,timeout=180) as f:
 for line in f:
  d=json.loads(line)
  if d.get("error"):raise RuntimeError(d["error"])
  print(d.get("status",""),d.get("completed",""),"/",d.get("total",""),flush=True)
  if d.get("status")=="success":break
 else:raise RuntimeError("Model pull ended before success")
'''
    run([sys.executable,'-u','-c',script,OLLAMA],3600,'Ollama download',cancellable=True)
    if not any(x.get('name',x.get('model'))==OLLAMA for x in ollama_tags() or []):raise RuntimeError('Ollama model not present after download')
    MODELS_DIR.mkdir(parents=True,exist_ok=True); (MODELS_DIR/'ollama-model.ok').write_text('ok',encoding='utf-8')

def preload_ollama():
    result=request('/api/generate',{'model':OLLAMA,'prompt':'','stream':False,'keep_alive':-1},timeout=180)
    if result.get('error') or not result.get('done'):raise RuntimeError(result.get('error','Ollama preload incomplete'))
    MODELS_DIR.mkdir(parents=True,exist_ok=True); (MODELS_DIR/'ollama-model.ok').write_text('ok',encoding='utf-8')

def release_ollama(model=None,strict=False):
    model=model or ollama_model()
    if not model:return
    try:request('/api/generate',{'model':model,'prompt':'','stream':False,'keep_alive':0},timeout=10)
    except Exception as e:
        if strict:raise RuntimeError('Ollama unload failed: '+str(e)) from e
        log('Ollama','Unload unavailable: '+str(e),'WARNING')

def loaded_ollama():
    if not ollama_model():return []
    try:return [dict(model=m.get('name',m.get('model')),device='Ollama',compute_type='resident') for m in request('/api/ps',timeout=.6).get('models',[]) if m.get('name',m.get('model'))==ollama_model()]
    except Exception:return []
