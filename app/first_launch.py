"""Cache-aware first-launch provisioning. Each missing component needs consent."""
from app import advanced_models as am, model_manager as mm, transcriber as tr
from app.dev_settings import log, settings, MODEL_REPOS
from app import download_telemetry as dt
import threading, time

STEPS=('large-v3-turbo','ollama',am.OLLAMA,am.SPEAKER)
_LOCK=threading.RLock()
_STATE={'status':'idle','steps':{k:'pending' for k in STEPS},'error':'','plans':{},'usage':{},'last_transfer':{},'next':None}
_TOKEN='' # only in process memory, never returned through API or saved


def state():
    with _LOCK:
        snapshot={**_STATE,'steps':dict(_STATE['steps']),'plans':dict(_STATE.get('plans',{})),'usage':dict(_STATE.get('usage',{})),'last_transfer':dict(_STATE.get('last_transfer',{}))}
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
    if not am.speaker_runtime_ready():return False
    p=am.speaker_dir()
    required=('config.yaml','embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz')
    if all((p/f).is_file() and (p/f).stat().st_size>0 for f in required):
        (am.MODELS_DIR/'speaker-weights.ok').write_text('ok',encoding='utf-8')
    return bool(am.speaker_path())


def _present(key,start_service=False):
    if key==STEPS[0]:return _cached_turbo()
    if key=='ollama':
        if am.ollama_tags() is not None:return True
        if start_service and am.ollama_exe():
            try:am.ensure_ollama(mm._run_gpu_command,mm.update)
            except Exception:return False
        return am.ollama_tags() is not None
    if key==am.OLLAMA:
        present=_qwen_ready()
        if present:_mark_qwen()
        return present
    return _speaker_ready()


def _estimate(key,token):
    try:
        if key==STEPS[0]:return dt.hf_estimate(MODEL_REPOS[key],token=token or None)
        if key==am.SPEAKER:return dt.hf_estimate(am.REPO,str(am.speaker_dir()),token or None)
        if key==am.OLLAMA:return dt.qwen_estimate()
    except Exception:pass # metadata is optional; never display fake bytes or expose auth errors
    return {'remaining_bytes':None,'total_bytes':None,'note':'Size unavailable until provider reports it.'}


def _record(key):
    transfer=mm.task().get('transfer') or {}
    with _LOCK:
        if transfer:
            _STATE.setdefault('last_transfer',{})[key]=dict(transfer)
        amount=transfer.get('transferred_bytes')
        usage=_STATE.setdefault('usage',{})
        if amount is not None and usage.get(key,0) is not None:usage[key]=usage.get(key,0)+amount
        else:usage[key]=None


def _scan(token,estimates=True):
    for key in STEPS:
        _set(key,'checking');mm.update(stage=f'Checking {key}',model=key)
        present=_present(key,start_service=True)
        _set(key,'ready' if present else 'missing')
    with _LOCK:
        missing=[k for k in STEPS if _STATE['steps'][k]!='ready']
        _STATE['next']=missing[0] if missing else None
    if estimates:
        for key in missing:
            mm.update(stage=f'Checking download size: {key}',model=key)
            plan=_estimate(key,token)
            with _LOCK:_STATE.setdefault('plans',{})[key]=plan
    return missing


def _worker(install,token,approved=None):
    global _TOKEN
    current=None;started=False
    try:
        missing=_scan(token,estimates=not install)
        if install and missing and missing[0]==approved:
            current=missing[0] # one confirmation authorizes exactly one component
            _set(current,'installing');mm.update(model=current,stage=f'Preparing {current}',started_at=time.time(),transfer={},percent=None)
            started=True
            if current==STEPS[0]:
                mm.update(stage='Downloading Faster-Whisper Large-v3 Turbo');mm._download(current,token=token)
            elif current=='ollama':am.ensure_ollama(mm._run_gpu_command,mm.update)
            elif current==am.OLLAMA:am.pull_ollama(mm._run_gpu_command,mm.update)
            else:
                if not am.speaker_runtime_ready():am.install_speaker(mm._run_gpu_command,mm.update)
                if not _speaker_ready():am.download_speaker(mm._run_gpu_command,mm.update,token)
            if mm._CANCEL.is_set():raise InterruptedError('Download paused; retry to reuse cached files.')
            if not _present(current):raise RuntimeError(f'{current} could not be verified. Retry setup.')
            _record(current);started=False;_set(current,'ready');mm.update(transfer={},percent=None)
            # Re-evaluate after installation, but no further downloads.
            missing=_scan(token,estimates=True)
        complete=not missing
        with _LOCK:
            _STATE.update(status='ready' if complete else 'missing',error='',next=missing[0] if missing else None)
            if complete:_TOKEN=''
        mm.update(status='done',stage='Required models ready' if complete else 'Review data usage and confirm the next download',percent=100,can_cancel=False)
        log('First launch','Required models ready' if complete else 'Waiting for next download confirmation')
        if complete and settings().preload_on_start:
            try:
                name=settings().model
                try:tr.cached_model_path(name)
                except Exception:name='large-v3-turbo'
                mm.start('preload',name)
            except ValueError:pass
    except Exception as exc:
        if started:_record(current)
        detail=str(exc).replace(token,'[credential redacted]') if token else str(exc)
        if current==am.SPEAKER and not isinstance(exc,InterruptedError):detail+=' — accept Community-1 terms and supply a valid Hugging Face read token if needed.'
        if current:_set(current,'missing')
        paused=isinstance(exc,InterruptedError)
        log('First launch',detail,'INFO' if paused else 'ERROR')
        mm.update(status='cancelled' if paused else 'error',stage=detail,error=detail,can_cancel=False)
        with _LOCK:
            _STATE.update(status='paused' if paused else 'error',error=detail,next=current or _STATE.get('next'))


def start(install=False,token='',component=None):
    global _TOKEN
    with mm._LOCK:
        if mm.busy():raise ValueError('Another model operation is active.')
        with _LOCK:
            if install and (not component or component!=_STATE.get('next')):raise ValueError('Confirm the currently listed next component.')
            if token:_TOKEN=token
            active_token=_TOKEN
            _STATE.update(status='working',error='')
        mm._CANCEL.clear();mm.update(status='running',stage='Checking required models',model='',error='',started_at=time.time(),percent=None,transfer={},can_cancel=False,action='setup' if install else 'setup_check')
        threading.Thread(target=_worker,args=(install,active_token,component),daemon=True).start()
    return state()


def maybe_start():
    with mm._LOCK:
        with _LOCK:idle=_STATE['status']=='idle'
        if idle:
            try:start()
            except ValueError:pass
