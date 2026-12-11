"""Single maintenance operation; model downloads are explicit and cancellable."""
from __future__ import annotations
import os, sys, time, threading, subprocess
from app.dev_settings import settings, log, MODELS, memory_info, gpu_info, CORES, VRAM_EST, RAM_EST
from app.process_utils import quiet_process_options
from app import transcriber as tr
from app import gpu_dependencies as gd

_LOCK=threading.RLock()
_TASK={'status':'idle','stage':'Ready','model':'','error':'','started_at':None,'percent':None}
_CANCEL=threading.Event()
_GPU_REPORT={"dlls":[],"runtime":None,"inference":None}

def task():
    with _LOCK: return dict(_TASK)

def busy(): return task()['status']=='running'

def update(**kw):
    with _LOCK: _TASK.update(kw)

def inventory():
    rows=[]
    for name in MODELS:
        try: tr.cached_model_path(name); installed=True
        except Exception: installed=False
        rows.append(dict(model=name,installed=installed,estimated_vram_mib=VRAM_EST[name],estimated_ram_gib=RAM_EST[name]))
    return rows

def status():
    return dict(task=task(),loaded=tr.loaded_models(),gpu_report=dict(_GPU_REPORT))

def _download(name):
    # No arbitrary commands or paths accepted. HF download output is read in real time.
    cmd=[sys.executable,'-u','-c','from huggingface_hub import snapshot_download; import sys; print(snapshot_download("Systran/faster-whisper-"+sys.argv[1], allow_patterns=["config.json","preprocessor_config.json","model.bin","tokenizer.json","vocabulary.*"]))',name]
    env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DISABLE_PROGRESS_BARS':'0','HF_HUB_ETAG_TIMEOUT':'15','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,env=env,**quiet_process_options())
    def reader():
        for line in proc.stdout:
            line=line.strip()
            if line: log('Model download',line)
    t=threading.Thread(target=reader,daemon=True); t.start(); started=time.monotonic()
    try:
        while proc.poll() is None:
            if _CANCEL.wait(.2): raise InterruptedError('Download cancelled')
            if time.monotonic()-started>3600: raise TimeoutError('Model download exceeded one hour; retry to resume cached files')
        t.join(2)
        if proc.returncode: raise RuntimeError(f'Model download failed (exit {proc.returncode}); see live logs')
        tr.cached_model_path(name)
    finally:
        if proc.poll() is None: proc.kill()
        proc.wait(); t.join(2)
        if proc.stdout: proc.stdout.close()

def _run_gpu_command(cmd, timeout, source):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', bufsize=1, **quiet_process_options())
    def reader():
        for line in proc.stdout:
            if line.strip(): log(source, line.strip())
    t=threading.Thread(target=reader,daemon=True); t.start()
    try:
        proc.wait(timeout=timeout)
        if proc.returncode:
            raise RuntimeError(f'{source} failed (exit {proc.returncode}); see Live logs')
    finally:
        if proc.poll() is None: proc.kill()
        proc.wait(); t.join(3)
        if proc.stdout: proc.stdout.close()


def _probe_cuda():
    update(stage='Checking individual CUDA libraries')
    rows=tr.windows_cuda_diagnostics(tr.configure_cuda_dlls()) if os.name=='nt' else []
    for row in rows:
        log('CUDA',f"{row['name']}: {'Loaded' if row['ok'] else row['error']}", 'INFO' if row['ok'] else 'WARNING')
    tr._CUDA_WORKS,tr._CUDA_REASON=tr.cuda_status()
    _GPU_REPORT.update(dlls=rows,runtime={'ok':tr._CUDA_WORKS,'error':tr._CUDA_REASON})
    log('CUDA',f'Runtime probe: {tr._CUDA_WORKS}; {tr._CUDA_REASON}')


def _repair_gpu():
    if os.name!='nt': raise RuntimeError('The pinned CUDA wheel repair is Windows-only')
    tr.release_models(); tr._CUDA_WORKS=None; tr._CUDA_REASON=''
    _GPU_REPORT.update(dlls=[],runtime=None,inference=None)
    commands=gd.repair_commands(gd.inventory())
    if not commands:
        log('GPU repair','All expected wheel files present; no packages reinstalled')
    for i,cmd in enumerate(commands,1):
        update(stage=f'Installing GPU package {i}/{len(commands)}: {cmd[-1]}',percent=None)
        _run_gpu_command(cmd,1800,'GPU repair')
    update(stage='Checking package requirements')
    _run_gpu_command([sys.executable,'-m','pip','check'],120,'GPU repair')
    _probe_cuda()
    if not tr._CUDA_WORKS:
        raise RuntimeError('CUDA runtime still unavailable: '+tr._CUDA_REASON+'; restart ClipForge and retest. See Live logs.')
    log('GPU repair','Runtime checks passed. Run CUDA inference test to verify actual GPU operation.')


def _worker(action,name):
    try:
        log('Models',f'{action}: {name}')
        if action=='download':
            update(stage=f'Downloading {name} · see live transfer logs'); _download(name)
        elif action=='preload':
            import numpy as np
            tr._STAGE.callback=lambda label:update(stage=label)
            try:
                model,device=tr._get_whisper_model(name)
                update(stage=f'Warming up {device.upper()} model')
                log('Models',f'Warm-up on {device}: {name}')
                def warm(m):
                    segments,_=m.transcribe(np.zeros(16000,dtype=np.float32),language='en',vad_filter=False,beam_size=1)
                    list(segments)
                try: warm(model)
                except Exception as exc:
                    if device!='cuda' or settings().device!='auto': raise
                    tr._CUDA_WORKS=False; tr._CUDA_REASON=str(exc)[:240]
                    log('CUDA','Warm-up failed; trying CPU: '+tr._CUDA_REASON,'WARNING')
                    tr.release_models(); del model
                    model,device=tr._get_whisper_model(name)
                    update(stage='Warming up CPU fallback'); warm(model)
                log('Models',f'Warm-up successful on {device}')
            finally: tr._STAGE.callback=None
        elif action=='release':
            update(stage='Releasing loaded models'); tr.release_models()
        elif action=='repair_gpu':
            _repair_gpu()
        elif action=='cuda_test':
            # An independent process guarantees no stale model or CPU fallback.
            tr.release_models(); _GPU_REPORT['inference']=None
            update(stage=f'Testing {name} CUDA inference (offline)')
            try:
                _run_gpu_command([sys.executable,'-u','-m','app.gpu_dependencies','--smoke',name],180,'CUDA inference')
            except Exception as exc:
                _GPU_REPORT['inference']={'ok':False,'model':name,'error':str(exc)}
                raise
            _GPU_REPORT['inference']={'ok':True,'model':name,'error':''}
            tr._CUDA_WORKS=None; tr._CUDA_REASON=''
        elif action=='probe':
            update(stage='Checking CUDA and video encoders')
            from app.hardware import benchmark, _FAILED, _LOCK as hwlock, available_encoders
            tr.release_models(); _GPU_REPORT['inference']=None
            _probe_cuda()
            with hwlock: benchmark.cache_clear(); _FAILED.clear()
            for k,v in available_encoders().items(): log('Encoder',f'{k}: {v}')
        update(status='done',stage=f'{action.capitalize()} complete',percent=100)
        log('Models',f'{action} complete')
    except Exception as exc:
        if action=='preload': tr.release_models()
        update(status='cancelled' if isinstance(exc,InterruptedError) else 'error',stage=str(exc),error=str(exc))
        log('Models',exc,'ERROR')

def start(action,name):
    if action not in ('download','preload','release','probe','repair_gpu','cuda_test') or name not in MODELS: raise ValueError('Invalid model operation')
    with _LOCK:
        if busy(): raise ValueError('Developer task is already running')
        _CANCEL.clear(); update(status='running',stage=f'Preparing {action}',model=name,error='',started_at=time.time(),percent=None,action=action)
        threading.Thread(target=_worker,args=(action,name),daemon=True).start()
        return task()

def cancel():
    with _LOCK:
        if busy() and _TASK.get('action')=='download': _CANCEL.set(); update(stage='Cancelling download')
        else: raise ValueError('Only model downloads can be interrupted safely; native model loading must finish')
    return task()
