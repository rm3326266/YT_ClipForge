"""Explicit local model maintenance. No shell, arbitrary package or model inputs."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
from app.config import DATA_DIR, BASE_DIR
from app.process_utils import quiet_process_options
from app.dev_settings import log

from app.worker_models import AI_MODELS, REQUIRED_MODELS, EDITOR_MODEL, LABELS
OLLAMA=EDITOR_MODEL
SPEAKER='community-1'
REPO='pyannote/speaker-diarization-community-1'
MODELS_DIR=DATA_DIR/'models'
API='http://127.0.0.1:11434'
# Do not let system proxy settings redirect local model requests.
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def speaker_dir(): return MODELS_DIR/SPEAKER

def speaker_python():
    return Path(sys.executable)

def speaker_runtime_marker():
    # Separate marker: a successful install in the old nested venv is not proof
    # that the active interpreter has the same dependencies.
    return MODELS_DIR/'speaker-main-runtime.ok'

def speaker_runtime_ready():
    try:
        data=json.loads(speaker_runtime_marker().read_text(encoding='utf-8'))
        return speaker_python().is_file() and data.get('python')==str(speaker_python()) and data.get('variant') in ('cpu','cuda')
    except (OSError,ValueError,TypeError,AttributeError): return False

def speaker_ready_path(path):
    p=Path(path)
    required=('config.yaml','embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz')
    try:return all((p/f).is_file() and (p/f).stat().st_size>0 for f in required)
    except OSError:return False

def speaker_path():
    external=os.getenv('CLIPFORGE_DIARIZATION_MODEL','').strip()
    if external: return external if Path(external).exists() else ''
    # Adopt complete weights from previous versions even if their marker is absent.
    return str(speaker_dir()) if speaker_ready_path(speaker_dir()) and speaker_runtime_ready() else ''

def request(endpoint,body=None,timeout=3):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(API+endpoint,data=data,headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=timeout) as r: return json.loads(r.read(4_000_000))

def ollama_tags():
    try: return request('/api/tags').get('models',[])
    except Exception: return None

def ollama_model():
    # Do not accept the previous model's marker or an environment override.
    return OLLAMA if set(REQUIRED_MODELS)<=installed_ollama() else ''


def installed_ollama():
    return {x.get('name',x.get('model')) for x in ollama_tags() or []}

def ollama_exe():
    exe=shutil.which('ollama')
    if exe:return exe
    if os.name=='nt' and os.getenv('LOCALAPPDATA'):
        p=Path(os.environ['LOCALAPPDATA'])/'Programs'/'Ollama'/'ollama.exe'
        if p.is_file():return str(p)
    return None

def inventory():
    tags=ollama_tags(); exe=ollama_exe(); installed=any(x.get('name',x.get('model'))==OLLAMA for x in tags or [])
    runtime=speaker_runtime_ready()
    weights=speaker_ready_path(speaker_dir())
    partial=not weights and any(speaker_dir().rglob('*.incomplete'))
    return [dict(model=name,kind='ollama',installed=any(x.get('name',x.get('model'))==name for x in tags or []),runtime=tags is not None or bool(exe),online=tags is not None,install_supported=os.name=='nt' and bool(shutil.which('winget')),detail=LABELS[name]) for name in AI_MODELS]+[dict(model=SPEAKER,kind='speaker',installed=bool(speaker_path()),weights_cached=weights,partial=partial,runtime=runtime,install_supported=True,detail='Speaker diarization · shared .venv · separate inference process')]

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

def test_speaker_cuda(run):
    run([str(speaker_python()),'-c','import torch; assert torch.cuda.is_available(), "CUDA unavailable: install CUDA runtime and check NVIDIA driver"; x=torch.ones(32,device="cuda"); assert x.sum().item()==32; torch.cuda.synchronize(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'],180,'Speaker CUDA test')


TORCH_VERSION='2.11.0'
PYANNOTE_VERSION='4.2.0'


def speaker_probe(run, cuda, *, full=False):
    """Check the actual active interpreter, not a marker from another venv."""
    script=("import torch, torchaudio; "
        f"assert torch.__version__.split('+')[0]=={TORCH_VERSION!r}, 'Unexpected Torch version'; "
        f"assert torchaudio.__version__.split('+')[0]=={TORCH_VERSION!r}, 'Unexpected torchaudio version'; "
        + ("assert torch.version.cuda and torch.version.cuda.startswith('12.8'), 'CUDA 12.8 build required'; " if cuda else "assert torch.version.cuda is None, 'CPU build required'; "))
    if full:
        script+=("from importlib.metadata import version; "
            f"assert version('pyannote.audio')=={PYANNOTE_VERSION!r}, 'Unexpected pyannote version'; "
            "from pyannote.audio import Pipeline; ")
    script+="print('Speaker runtime verified:', torch.__version__)"
    try:
        run([str(speaker_python()),'-c',script],180,'Speaker runtime check')
        if full: run([str(speaker_python()),'-m','pip','check'],120,'Speaker dependency check')
        return True
    except (RuntimeError,TimeoutError,subprocess.SubprocessError): return False


def install_speaker(run,update,repair=False,cuda=None):
    from app.config import has_nvidia_gpu
    MODELS_DIR.mkdir(parents=True,exist_ok=True)
    marker=speaker_runtime_marker()
    if cuda is None:
        # Keep a verified CUDA build if nvidia-smi is temporarily unavailable.
        cuda=has_nvidia_gpu() or (speaker_runtime_ready() and json.loads(marker.read_text(encoding='utf-8')).get('variant')=='cuda')
    variant='cu128' if cuda else 'cpu'
    py=str(speaker_python())
    update(stage='Checking Community-1 dependencies in active .venv')
    healthy=speaker_probe(run,cuda,full=True)
    if not repair and healthy:
        update(stage='Community-1 dependencies already installed; reusing .venv')
    else:
        marker.unlink(missing_ok=True)
        torch_ok=speaker_probe(run,cuda)
        if repair or not torch_ok:
            update(stage='Installing PyTorch '+('CUDA 12.8' if cuda else 'CPU')+' in .venv')
            # Only replace Torch when its build/version is wrong or explicit repair requested.
            run([py,'-m','pip','install','--disable-pip-version-check','--force-reinstall',
                 '--index-url','https://download.pytorch.org/whl/'+variant,
                 'torch=='+TORCH_VERSION,'torchaudio=='+TORCH_VERSION],3600,'Speaker PyTorch '+variant)
        constraints=MODELS_DIR/'speaker-constraints.txt'
        constraints.write_text('torch=='+TORCH_VERSION+'\ntorchaudio=='+TORCH_VERSION+'\n',encoding='utf-8')
        update(stage='Installing Community-1 dependencies in .venv')
        # Resolve the application and speaker requirements together; do not upgrade
        # already-satisfied application packages unnecessarily.
        run([py,'-m','pip','install','--disable-pip-version-check','-c',str(constraints),
             '-r',str(BASE_DIR/'requirements.txt'),'-r',str(BASE_DIR/'requirements-diarization.txt')],1800,'Speaker dependencies')
        if repair:
            run([py,'-m','pip','install','--disable-pip-version-check','--force-reinstall','--no-deps',
                 'pyannote.audio=='+PYANNOTE_VERSION],1800,'Speaker package repair')
        if not speaker_probe(run,cuda,full=True):
            raise RuntimeError('Community-1 dependencies could not be verified in .venv; close ClipForge and run setup.bat --repair-speaker.')
    marker.write_text(json.dumps({'python':py,'variant':'cuda' if cuda else 'cpu'}),encoding='utf-8')
    if cuda: test_speaker_cuda(run)


def download_speaker(run,update,token='',force=False):
    MODELS_DIR.mkdir(parents=True,exist_ok=True)
    (MODELS_DIR/'speaker-weights.ok').unlink(missing_ok=True)
    update(stage='Downloading Community-1 weights · see live logs')
    env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DOWNLOAD_TIMEOUT':'60','HF_HUB_DISABLE_XET':'1'}
    if token:env['HF_TOKEN']=token
    run([sys.executable,'-u','-m','app.download_telemetry','hf',REPO,str(int(force)),str(speaker_dir())],3600,'Speaker download',env=env,cancellable=True)
    if not speaker_ready_path(speaker_dir()):raise RuntimeError('Incomplete speaker model; accept the model terms on Hugging Face and retry with a read token.')
    (MODELS_DIR/'speaker-weights.ok').write_text('ok',encoding='utf-8')

def pull_ollama(run,update,model=None):
    model=model or OLLAMA
    if model not in AI_MODELS:raise ValueError('Unsupported local worker model')
    update(stage=f'Downloading / refreshing {model} · see live logs')
    run([sys.executable,'-u','-m','app.download_telemetry','ollama',model],3600,'Ollama download',cancellable=True)
    if model not in installed_ollama():raise RuntimeError('Ollama model not present after download')
    MODELS_DIR.mkdir(parents=True,exist_ok=True); (MODELS_DIR/'ollama-model.ok').write_text('ok',encoding='utf-8')

def preload_ollama(model=None):
    model=model or OLLAMA
    release_ollama()
    body={'model':model,'prompt':'','stream':False,'keep_alive':-1,'options':{'num_ctx':4096}}
    if 'instruct-2507' not in model:body['think']=False
    result=request('/api/generate',body,timeout=180)
    if result.get('error') or not result.get('done'):raise RuntimeError(result.get('error','Ollama preload incomplete'))
    MODELS_DIR.mkdir(parents=True,exist_ok=True); (MODELS_DIR/'ollama-model.ok').write_text('ok',encoding='utf-8')

def release_ollama(model=None,strict=False):
    # Only unload ClipForge's supported models; don't disturb unrelated apps.
    names=[model] if model else [m['model'] for m in loaded_ollama()]
    for name in names:
        try:request('/api/generate',{'model':name,'prompt':'','stream':False,'keep_alive':0},timeout=10)
        except Exception as e:
            if strict:raise RuntimeError('Ollama unload failed: '+str(e)) from e
            log('Ollama','Unload unavailable: '+str(e),'WARNING')

def loaded_ollama():
    try:return [dict(model=m.get('name',m.get('model')),device='Ollama',compute_type='resident') for m in request('/api/ps',timeout=.6).get('models',[]) if m.get('name',m.get('model')) in AI_MODELS]
    except Exception:return []
