"""Single maintenance operation; model downloads are explicit and cancellable."""
from __future__ import annotations
import os, sys, time, threading, subprocess
from app.dev_settings import settings, log, MODELS, MODEL_REPOS, memory_info, gpu_info, CORES, VRAM_EST, RAM_EST
from app.process_utils import quiet_process_options
from app import transcriber as tr
from app import gpu_dependencies as gd
from app import advanced_models as am, diarization as dia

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
    return rows + am.inventory()

def status():
    # Avoid taking the speaker worker lock while a long model load is in progress.
    resident=tr.loaded_models()+am.loaded_ollama()
    if not busy() and dia.loaded():resident.append(dict(model=am.SPEAKER,device=dia.loaded_device(),compute_type='resident'))
    return dict(task=task(),loaded=resident,gpu_report=dict(_GPU_REPORT))

def release_all():
    tr.release_models(); dia.release(); am.release_ollama()


def _download(name, force=False, token=""):
    # No arbitrary commands or paths accepted. HF download output is read in real time.
    cmd=[sys.executable,'-u','-c','from huggingface_hub import snapshot_download; import os, sys; print(snapshot_download(sys.argv[1], token=os.environ.get("HF_TOKEN") or None, allow_patterns=["config.json","preprocessor_config.json","model.bin","tokenizer.json","vocabulary.*"], force_download=sys.argv[2]=="1"))',MODEL_REPOS[name],str(int(force))]
    env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DISABLE_PROGRESS_BARS':'0','HF_HUB_ETAG_TIMEOUT':'15','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
    if token:env['HF_TOKEN']=token
    secret=env.get('HF_TOKEN','')
    if secret:log('Model download','Hugging Face authentication supplied for this transfer (token hidden)')
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1,env=env,**quiet_process_options())
    def reader():
        for line in proc.stdout:
            line=line.strip()
            if line: log('Model download',line.replace(secret,'[credential redacted]') if secret else line)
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

def _run_gpu_command(cmd, timeout, source, *, env=None, cancellable=False):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', bufsize=1, env=env, **quiet_process_options())
    def reader():
        for line in proc.stdout:
            if line.strip():
                text=line.strip(); secret=(env or {}).get('HF_TOKEN','')
                log(source,text.replace(secret,'[credential redacted]') if secret else text)
    t=threading.Thread(target=reader,daemon=True); t.start()
    try:
        started=time.monotonic()
        while proc.poll() is None:
            if cancellable and _CANCEL.wait(.2):raise InterruptedError('Download cancelled')
            if not cancellable:time.sleep(.2)
            if time.monotonic()-started>timeout:raise TimeoutError(f'{source} timed out')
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


def _worker(action,name,token=""):
    try:
        log('Models',f'{action}: {name}')
        if name==am.OLLAMA and action in ('install','repair','download','refresh','preload','unload'):
            if action=='unload':am.release_ollama(am.OLLAMA,strict=True)
            elif action in ('install','repair'):am.ensure_ollama(_run_gpu_command,update,repair=action=='repair')
            else:
                if not (am.ollama_exe() or am.ollama_tags() is not None):raise RuntimeError('Install Ollama runtime first.')
                am.ensure_ollama(_run_gpu_command,update)
                if action=='preload':
                    tr.release_models();dia.release();update(stage='Loading Qwen into Ollama memory');am.preload_ollama()
                else:am.pull_ollama(_run_gpu_command,update)
        elif name==am.SPEAKER and action in ('speaker_cuda_install','speaker_cuda_repair','speaker_cuda_test'):
            dia.release(); tr.release_models(); am.release_ollama()
            if action=='speaker_cuda_test':
                update(stage='Testing speaker PyTorch CUDA allocation'); am.test_speaker_cuda(_run_gpu_command)
            else: am.install_speaker(_run_gpu_command,update,repair=action=='speaker_cuda_repair',cuda=True)
        elif name==am.SPEAKER and action in ('install','repair','download','refresh','preload','unload'):
            if action=='unload':dia.release()
            elif action=='preload':
                tr.release_models();am.release_ollama();update(stage='Loading Community-1 on selected device');dia.preload()
            elif action in ('install','repair'):
                dia.release();tr.release_models();am.release_ollama();am.install_speaker(_run_gpu_command,update,repair=action=='repair')
            else:
                dia.release();am.download_speaker(_run_gpu_command,update,token,force=action=='refresh')
        elif action in ('download','refresh','repair'):
            if action=='repair':tr.release_models()
            update(stage=f'Downloading {name} · see live transfer logs'); _download(name,force=action=='repair',token=token)
        elif action=='preload':
            import numpy as np
            dia.release();am.release_ollama()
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
            update(stage='Releasing loaded models'); release_all()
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
        if action=='preload':
            tr.release_models();dia.release()
            if name==am.OLLAMA:am.release_ollama(am.OLLAMA)
        detail=str(exc).replace(token,'[credential redacted]') if token else str(exc)
        update(status='cancelled' if isinstance(exc,InterruptedError) else 'error',stage=detail,error=detail)
        log('Models',detail,'ERROR')

def start(action,name,token=''):
    allowed=('download','refresh','repair','preload','release','probe','repair_gpu','cuda_test') if name in MODELS else ('download','refresh','repair','install','preload','unload','speaker_cuda_install','speaker_cuda_repair','speaker_cuda_test') if name==am.SPEAKER else ('download','refresh','repair','install','preload','unload') if name==am.OLLAMA else ()
    if action not in allowed:raise ValueError('Invalid model operation')
    if token and not ((name in MODELS and action in ('download','refresh','repair')) or (name==am.SPEAKER and action in ('download','refresh'))):raise ValueError('Token only accepted for Hugging Face model downloads or cache repair')
    with _LOCK:
        if busy(): raise ValueError('Developer task is already running')
        _CANCEL.clear(); update(status='running',stage=f'Preparing {action}',model=name,error='',started_at=time.time(),percent=None,action=action)
        threading.Thread(target=_worker,args=(action,name,token),daemon=True).start()
        return task()

def cancel():
    with _LOCK:
        if busy() and _TASK.get('action') in ('download','refresh'): _CANCEL.set(); update(stage='Cancelling download')
        else: raise ValueError('Only model downloads can be interrupted safely; native model loading must finish')
    return task()
