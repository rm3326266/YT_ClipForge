"""Single maintenance operation; model downloads are explicit and cancellable."""
from __future__ import annotations
import os, sys, time, threading, subprocess, tempfile, json
from pathlib import Path
from app.download_telemetry import PREFIX
from app.dev_settings import settings, log, MODELS, MODEL_REPOS, memory_info, gpu_info, CORES, VRAM_EST, RAM_EST
from app.process_utils import quiet_process_options
from app import transcriber as tr
from app import gpu_dependencies as gd
from app import advanced_models as am, diarization as dia, cache_repair as cr

_LOCK=threading.RLock()
_TASK={'status':'idle','stage':'Ready','model':'','error':'','started_at':None,'percent':None}
_CANCEL=threading.Event()
_GPU_REPORT={"dlls":[],"runtime":None,"inference":None}

def task():
    with _LOCK: return dict(_TASK)

def busy(): return task()['status']=='running'

def update(**kw):
    with _LOCK: _TASK.update(kw)

def _partial_hf_cache(name):
    try:
        from huggingface_hub import constants
        root=Path(constants.HF_HUB_CACHE)/('models--'+MODEL_REPOS[name].replace('/','--'))
        return any((root/'blobs').glob('*.incomplete')) or any(p.is_file() for p in (root/'snapshots').glob('*/*'))
    except (OSError,ImportError):return False


def inventory():
    rows=[]
    for name in MODELS:
        try: tr.cached_model_path(name); installed=True
        except Exception: installed=False
        rows.append(dict(model=name,installed=installed,partial=not installed and _partial_hf_cache(name),estimated_vram_mib=VRAM_EST[name],estimated_ram_gib=RAM_EST[name]))
    return rows + am.inventory()

def status():
    # Avoid taking the speaker worker lock while a long model load is in progress.
    resident=tr.loaded_models()+am.loaded_ollama()
    if not busy() and dia.loaded():resident.append(dict(model=am.SPEAKER,device=dia.loaded_device(),compute_type='resident'))
    return dict(task=task(),loaded=resident,gpu_report=dict(_GPU_REPORT))

def release_all():
    tr.release_models(); dia.release(); am.release_ollama()


def _download(name, force=False, token=""):
    cmd=[sys.executable,'-u','-m','app.download_telemetry','hf',MODEL_REPOS[name],str(int(force))]
    env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DISABLE_XET':'1','HF_HUB_ETAG_TIMEOUT':'15','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
    if token:env['HF_TOKEN']=token
    if env.get('HF_TOKEN'):log('Model download','Hugging Face authentication supplied for this transfer (token hidden)')
    _run_gpu_command(cmd,3600,'Model download',env=env,cancellable=True)
    tr.cached_model_path(name)


def _transfer_event(line):
    if not line.startswith(PREFIX):return False
    try:
        data=json.loads(line[len(PREFIX):]);allowed={'total_bytes','available_bytes','transferred_bytes','remaining_bytes','files_done','files_total','elapsed','phase'}
        data={k:v for k,v in data.items() if k in allowed}
        with _LOCK:
            old=_TASK.get('transfer') or {};d={**old,**data}
            elapsed=d.get('elapsed') or 0;amount=d.get('transferred_bytes');left=d.get('remaining_bytes');total=d.get('total_bytes');available=d.get('available_bytes')
            speed=amount/elapsed if amount is not None and elapsed>0 else None
            d.update(speed_bps=speed,eta_seconds=left/speed if left is not None and speed and speed>0 else None)
            _TASK.update(transfer=d,percent=min(100,100*available/total) if total and available is not None else None)
        return True
    except (ValueError,TypeError):return False


def _run_gpu_command(cmd, timeout, source, *, env=None, cancellable=False):
    # Cooperative pause marker: the child closes network/file contexts at a
    # progress checkpoint. A stalled download child can be stopped after grace;
    # package installers are deliberately not interruptible.
    with tempfile.TemporaryDirectory(prefix='clipforge-transfer-') as tmp:
        marker=Path(tmp)/'pause';child_env={**(os.environ if env is None else env)}
        if cancellable:child_env['CF_CANCEL_FILE']=str(marker);update(can_cancel=True)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1, env=child_env, **quiet_process_options())
        except Exception:
            if cancellable:update(can_cancel=False)
            raise
        def reader():
            for line in proc.stdout:
                text=line.strip()
                if text and not (cancellable and _transfer_event(text)):
                    secret=child_env.get('HF_TOKEN','');log(source,text.replace(secret,'[credential redacted]') if secret else text)
        t=threading.Thread(target=reader,daemon=True); t.start()
        pause_at=None
        try:
            started=time.monotonic()
            while proc.poll() is None:
                if cancellable and _CANCEL.is_set():
                    if pause_at is None:marker.touch();pause_at=time.monotonic()
                    if time.monotonic()-pause_at>65:raise InterruptedError('Download paused after network stall; partial cache retained.')
                time.sleep(.15)
                if time.monotonic()-started>timeout:raise TimeoutError(f'{source} timed out; retry to reuse cached files')
            t.join(3)
            if cancellable and (proc.returncode==130 or _CANCEL.is_set()):raise InterruptedError('Download paused; retry to reuse cached files.')
            if proc.returncode:raise RuntimeError(f'{source} failed (exit {proc.returncode}); see Live logs')
        finally:
            if proc.poll() is None:proc.kill()
            proc.wait();t.join(3)
            if proc.stdout:proc.stdout.close()
            if cancellable:update(can_cancel=False)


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


def _verify_or_repair(action,name,token):
    update(stage=f'Verifying {name} files and checksums')
    plan=cr.plan(name,token or None)
    update(repair_plan=plan)
    if plan['healthy'] is True:
        return 'Model cache is healthy. No download required.'
    if plan['healthy'] is None:
        return plan.get('note','Full integrity verification unavailable.')
    if action=='verify':
        size=plan['remaining_bytes']
        return f"{len(plan['files'])} missing or damaged files; estimated repair: {size/1e6:.1f} MB" if size is not None else 'Missing or damaged files; repair size unavailable.'
    release_all()
    if name in am.AI_MODELS:
        # Quarantine only checksum-confirmed damaged local blobs after approval.
        # Retain originals for recovery; shared healthy layers are untouched.
        cr.quarantine_qwen(plan)
        am.ensure_ollama(_run_gpu_command,update)
        am.pull_ollama(_run_gpu_command,update,name)
    else:
        repo=am.REPO if name==am.SPEAKER else MODEL_REPOS[name]
        env={**os.environ,'HF_HUB_DISABLE_SYMLINKS_WARNING':'1','HF_HUB_DISABLE_XET':'1','HF_HUB_DOWNLOAD_TIMEOUT':'60'}
        if token:env['HF_TOKEN']=token
        with tempfile.TemporaryDirectory(prefix='clipforge-repair-') as tmp:
            manifest=Path(tmp)/'repair.json';manifest.write_text(json.dumps(plan),encoding='utf-8')
            cmd=[sys.executable,'-u','-m','app.download_telemetry','hf-repair',repo,str(manifest)]
            if name==am.SPEAKER:cmd.append(str(am.speaker_dir()))
            update(stage=f'Repairing {len(plan["files"])} files')
            _run_gpu_command(cmd,3600,'Model repair',env=env,cancellable=True)
        if name==am.SPEAKER and am.speaker_ready_path(am.speaker_dir()):
            (am.MODELS_DIR/'speaker-weights.ok').write_text('ok',encoding='utf-8')
    verified=cr.plan(name,token or None)
    update(repair_plan=verified)
    if verified['healthy'] is False:raise RuntimeError('Repair finished but some files could not be verified.')
    return 'Model repair complete.'


def _worker(action,name,token=""):
    try:
        log('Models',f'{action}: {name}')
        if action in ('verify','repair'):
            result=_verify_or_repair(action,name,token)
            update(status='done',stage=result,percent=100)
            log('Models',result);return
        if action=='refresh':
            inventory();update(status='done',stage='Local cache inventory refreshed. No downloads.',percent=100);return
        if name in am.AI_MODELS and action in ('install','repair','download','refresh','preload','unload'):
            if action=='unload':am.release_ollama(name,strict=True)
            elif action in ('install','repair'):am.ensure_ollama(_run_gpu_command,update,repair=action=='repair')
            else:
                if not (am.ollama_exe() or am.ollama_tags() is not None):raise RuntimeError('Install Ollama runtime first.')
                am.ensure_ollama(_run_gpu_command,update)
                if action=='preload':
                    tr.release_models();dia.release();update(stage='Loading Qwen into Ollama memory');am.preload_ollama(name)
                else:am.pull_ollama(_run_gpu_command,update,name)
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
                if not am.speaker_runtime_ready():raise RuntimeError('Community-1 dependencies are missing. Close ClipForge and run setup.bat first.')
                dia.release();am.download_speaker(_run_gpu_command,update,token,force=False)
        elif action in ('download','refresh','repair'):
            if action=='repair':tr.release_models()
            update(stage=f'Downloading {name} · see live transfer logs'); _download(name,force=False,token=token)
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
        elif action=='unload':
            tr.release_models()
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
            if name in am.AI_MODELS:am.release_ollama(name)
        detail=str(exc).replace(token,'[credential redacted]') if token else str(exc)
        update(status='cancelled' if isinstance(exc,InterruptedError) else 'error',stage=detail,error=detail)
        log('Models',detail,'ERROR')

def start(action,name,token=''):
    allowed=('download','refresh','verify','repair','preload','unload','release','probe','repair_gpu','cuda_test') if name in MODELS else ('download','refresh','verify','repair','install','preload','unload','speaker_cuda_install','speaker_cuda_repair','speaker_cuda_test') if name==am.SPEAKER else ('download','refresh','verify','repair','install','preload','unload') if name in am.AI_MODELS else ()
    if action not in allowed:raise ValueError('Invalid model operation')
    if token and not ((name in MODELS or name==am.SPEAKER) and action in ('download','refresh','verify','repair')):raise ValueError('Token only accepted for Hugging Face model downloads or cache repair')
    with _LOCK:
        if busy(): raise ValueError('Developer task is already running')
        _CANCEL.clear(); update(status='running',stage=f'Preparing {action}',model=name,error='',started_at=time.time(),percent=None,action=action,transfer={},repair_plan=None,can_cancel=False)
        threading.Thread(target=_worker,args=(action,name,token),daemon=True).start()
        return task()

def cancel():
    with _LOCK:
        if busy() and _TASK.get('can_cancel') and _TASK.get('action') in ('download','refresh','repair','setup'): _CANCEL.set(); update(stage='Cancelling download')
        else: raise ValueError('Only model downloads can be interrupted safely; native model loading must finish')
    return task()


def start_dependency(action,name='',force=False):
    from app import dependency_manager as dm
    if action not in ('check','repair'):raise ValueError('Invalid dependency operation')
    if action=='repair':dm.repair_command(name,force)
    def worker():
        try:
            if action=='check':dm.check_updates()
            else:
                release_all();dm.repair(name,force,_run_gpu_command)
            update(status='done',stage='Dependency check complete' if action=='check' else 'Dependency repair complete. Restart ClipForge.',percent=100)
        except Exception as exc:
            # pip output is available in sanitized live logs; avoid copying URLs from exceptions.
            detail='Dependency operation failed. See Live logs; restart if repair was attempted.'
            log('Dependencies',type(exc).__name__+': '+detail,'ERROR');update(status='error',stage=detail,error=detail)
    with _LOCK:
        if busy():raise ValueError('Developer task is already running')
        update(status='running',stage='Checking online package versions' if action=='check' else f'Repairing {name}',model=name,error='',started_at=time.time(),percent=None,action='dependency_'+action,transfer={},repair_plan=None,can_cancel=False)
        threading.Thread(target=worker,daemon=True).start()
        return task()
