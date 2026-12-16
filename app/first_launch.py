"""First-launch provisioning: inspect actual local assets, install only missing ones."""
from app import advanced_models as am, model_manager as mm, transcriber as tr
from app.dev_settings import log, settings
import threading, time

STEPS=('large-v3-turbo','ollama',am.OLLAMA,am.SPEAKER)
_LOCK=threading.RLock()
_STATE={'status':'idle','steps':{k:'pending' for k in STEPS},'error':''}

def state():
    with _LOCK: snapshot={**_STATE,'steps':dict(_STATE['steps'])}
    return {**snapshot,'task':mm.task()}

def ready():
    with _LOCK:return _STATE['status']=='ready'

def _set(key,value):
    with _LOCK:_STATE['steps'][key]=value

def _cached_turbo():
    try:tr.cached_model_path('large-v3-turbo');return True
    except Exception:return False

def _qwen_ready():
    return any(x.get('name',x.get('model'))==am.OLLAMA for x in am.ollama_tags() or [])

def _mark_qwen():
    am.MODELS_DIR.mkdir(parents=True,exist_ok=True)
    (am.MODELS_DIR/'ollama-model.ok').write_text('ok',encoding='utf-8')

def _speaker_ready():
    if am.speaker_path():return True
    # Adopt a complete local snapshot even if an older version lost its marker.
    if not am.speaker_runtime_ready():return False
    p=am.speaker_dir()
    required=('config.yaml','embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz')
    if all((p/f).is_file() and (p/f).stat().st_size>0 for f in required):
        (am.MODELS_DIR/'speaker-weights.ok').write_text('ok',encoding='utf-8')
    return bool(am.speaker_path())

def _cancel_check():
    if mm._CANCEL.is_set():raise InterruptedError('Setup cancelled; retry to reuse completed downloads.')

def _worker(install,token):
    current=STEPS[0]
    try:
        for current in STEPS:
            _cancel_check();_set(current,'checking');mm.update(stage=f'Checking {current}',model=current)
            if current==STEPS[0]:
                present=_cached_turbo()
                if install and not present:
                    _set(current,'installing');mm.update(stage='Downloading Faster-Whisper Large-v3 Turbo');mm._download(current,token=token);present=_cached_turbo()
            elif current=='ollama':
                present=am.ollama_tags() is not None
                # Start existing local service even on check-only, never install without confirmation.
                if not present and (install or am.ollama_exe()):
                    _set(current,'installing' if install else 'checking');am.ensure_ollama(mm._run_gpu_command,mm.update);present=am.ollama_tags() is not None
            elif current==am.OLLAMA:
                present=_qwen_ready()
                if install and not present:
                    _set(current,'installing');am.pull_ollama(mm._run_gpu_command,mm.update);present=_qwen_ready()
                if present:_mark_qwen()
            else:
                present=_speaker_ready()
                if install and not present:
                    _set(current,'installing')
                    if not am.speaker_runtime_ready():am.install_speaker(mm._run_gpu_command,mm.update)
                    # Existing successful weights do not require a new token or transfer.
                    if not _speaker_ready():am.download_speaker(mm._run_gpu_command,mm.update,token)
                    present=_speaker_ready()
            _set(current,'ready' if present else 'missing')
            if install and not present:raise RuntimeError(f'{current} could not be verified. Retry setup.')
        _cancel_check()
        with _LOCK:
            complete=all(v=='ready' for v in _STATE['steps'].values())
            _STATE.update(status='ready' if complete else 'missing',error='')
        mm.update(status='done',stage='Required models ready' if complete else 'Required models missing',percent=100)
        log('First launch','Required models ready' if complete else 'Missing models need setup')
        if complete and settings().preload_on_start:
            try:
                name=settings().model
                try:tr.cached_model_path(name)
                except Exception:name='large-v3-turbo'
                mm.start('preload',name)
            except ValueError:pass
    except Exception as exc:
        detail=str(exc).replace(token,'[credential redacted]') if token else str(exc)
        if current==am.SPEAKER and 'download' in detail.lower():detail+=' — accept Community-1 terms and supply a valid Hugging Face read token if needed.'
        _set(current,'missing'); log('First launch',detail,'ERROR')
        mm.update(status='cancelled' if isinstance(exc,InterruptedError) else 'error',stage=detail,error=detail)
        with _LOCK:_STATE.update(status='error',error=detail)

def start(install=False,token=''):
    # Same maintenance lock as Developer operations; no competing model tasks.
    with mm._LOCK:
        if mm.busy():raise ValueError('Another model operation is active.')
        with _LOCK:
            _STATE.update(status='working',error='',steps={k:'pending' for k in STEPS})
        mm._CANCEL.clear();mm.update(status='running',stage='Checking required models',model='',error='',started_at=time.time(),percent=None,action='setup' if install else 'setup_check')
        threading.Thread(target=_worker,args=(install,token),daemon=True).start()
    return state()

def maybe_start():
    with mm._LOCK:
        with _LOCK:idle=_STATE['status']=='idle'
        if idle:
            try:start()
            except ValueError:pass
