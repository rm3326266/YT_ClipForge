from __future__ import annotations

import subprocess
from app.process_utils import quiet_process_options
import os, hashlib, json, uuid, gc
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Optional

from app.config import get_ffmpeg_exe, DATA_DIR
from app.models import WordTiming
from app.dev_settings import settings, log, check_ram, check_vram, MODELS, MODEL_REPOS

_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: dict[tuple[str, str, str], object] = {}
_CUDA_WORKS: Optional[bool] = None
_CUDA_REASON = ''
_DLL_HANDLES = {}
_LOADED_DLLS = {}
_DLL_LOCK = threading.RLock()


def _nvidia_dll_dirs(site_packages: Path) -> list[Path]:
    """Find installed NVIDIA wheel library directories (bin or lib)."""
    root = site_packages / 'nvidia'
    result = set()
    if root.is_dir():
        # NVIDIA wheels have used both bin/lib and version-specific subdirectories.
        for path in root.rglob('*.dll'):
            if path.is_file():
                result.add(path.parent.resolve())
    return sorted(result, key=str)


def configure_cuda_dlls() -> list[Path]:
    """Register venv DLL paths before importing or initializing CTranslate2."""
    if os.name != 'nt':
        return []
    with _DLL_LOCK:
        dirs = _nvidia_dll_dirs(Path(sysconfig.get_path('purelib')))
        existing = os.environ.get('PATH', '').split(os.pathsep)
        # Support system CUDA installs as well as wheels.
        for entry in existing:
            if entry and any((Path(entry) / dll).is_file() for dll in ('cudart64_12.dll','cublas64_12.dll','cudnn64_9.dll')):
                path = Path(entry).resolve()
                if path not in dirs: dirs.append(path)
        known = {os.path.normcase(str(d)) for d in dirs}
        os.environ['PATH'] = os.pathsep.join([str(d) for d in dirs] + [d for d in existing if os.path.normcase(d) not in known])
        for d in dirs:
            if str(d) not in _DLL_HANDLES:
                _DLL_HANDLES[str(d)] = os.add_dll_directory(str(d))
        return dirs


def windows_cuda_diagnostics(dirs: list[Path]) -> list[dict]:
    import ctypes
    rows = []
    with _DLL_LOCK:
        for dll in ('cudart64_12.dll', 'cublasLt64_12.dll', 'cublas64_12.dll', 'cudnn64_9.dll', 'cudnn_ops64_9.dll'):
            path = next((d / dll for d in dirs if (d / dll).is_file()), None)
            try:
                if dll not in _LOADED_DLLS:
                    _LOADED_DLLS[dll] = ctypes.WinDLL(str(path) if path else dll)
                rows.append(dict(name=dll, ok=True, path=str(path or 'Windows DLL loader'), error=''))
            except OSError as exc:
                rows.append(dict(name=dll, ok=False, path=str(path or ''), error=str(exc)))
    return rows


def _check_windows_cuda_dlls(dirs: list[Path]) -> None:
    failures = [r for r in windows_cuda_diagnostics(dirs) if not r['ok']]
    if failures:
        raise RuntimeError('; '.join(f"{r['name']} missing or could not load: {r['error']}" for r in failures))


def cuda_status():
    """Probe the actual inference runtime independently from NVENC/nvidia-smi."""
    try:
        dirs = configure_cuda_dlls()
        import ctranslate2 as ct
        if ct.get_cuda_device_count() < 1: return False, 'No CUDA device accessible to CTranslate2'
        if 'int8_float16' not in ct.get_supported_compute_types('cuda'): return False, 'CUDA INT8/FP16 unsupported'
        if os.name == 'nt':
            _check_windows_cuda_dlls(dirs)
        return True, ''
    except Exception as e: return False, str(e)[:240]



def _extract_wav_slice(media_path: Path, start: float, end: float, out_wav: Path, check_cancel=lambda:None) -> None:
    ffmpeg_exe = get_ffmpeg_exe()
    dur = max(0.5, end - start)
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(media_path),
        "-map", "0:a:0",
        "-vn", "-sn", "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    import time
    with tempfile.TemporaryFile() as errors:
        proc=subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=errors, **quiet_process_options())
        started=time.monotonic()
        try:
            while proc.poll() is None:
                check_cancel()
                if time.monotonic()-started>120: raise RuntimeError('Audio slice extraction exceeded 120 seconds')
                time.sleep(.1)
            if proc.returncode:
                errors.seek(0); raise RuntimeError('ffmpeg audio slice failed: '+errors.read().decode(errors='replace')[-500:])
        finally:
            if proc.poll() is None: proc.kill()
            proc.wait()


_STAGE = threading.local()

def _stage(label):
    log('Faster-Whisper',label)
    cb=getattr(_STAGE,'callback',None)
    if cb: cb(label)


def _missing_model_files(path):
    required=("model.bin", "config.json", "tokenizer.json")
    missing=[]
    for name in required:
        try:
            file=path/name
            if not file.is_file() or file.stat().st_size==0:missing.append(name)
        except OSError:missing.append(name)
    return missing


def cached_model_path(model_size):
    """Resolve a complete local CT2 snapshot, including commit-pinned downloads.

    The transfer worker downloads individual files by commit SHA. Hugging Face
    need not create refs/main for that operation, so a branch-only lookup can
    fail even when every required model file has already been downloaded.
    Keep inference strictly local; never trigger implicit downloads here.
    """
    if model_size not in MODELS: raise ValueError("Unsupported Faster-Whisper model")
    from huggingface_hub import constants
    repo=MODEL_REPOS[model_size]
    storage=Path(constants.HF_HUB_CACHE)/('models--'+repo.replace('/','--'))
    snapshots=storage/'snapshots'
    candidates=[]
    try:
        revision=(storage/'refs'/'main').read_text(encoding='utf-8').strip()
        if revision and Path(revision).name==revision and revision not in ('.','..'):
            candidates.append(snapshots/revision)
    except (OSError,UnicodeError):pass
    try:
        folders=[p for p in snapshots.iterdir() if p.is_dir()]
        candidates.extend(sorted(folders,key=lambda p:p.stat().st_mtime,reverse=True))
    except OSError:pass
    for path in dict.fromkeys(candidates):
        if not _missing_model_files(path):return str(path)
    # Compatibility with a cache created through an older Faster-Whisper alias.
    try:
        from faster_whisper.utils import download_model
        path=Path(download_model(repo if model_size=='hinglish-apex' else model_size,local_files_only=True))
        if not _missing_model_files(path):return str(path)
    except Exception:pass
    raise RuntimeError(f'No complete local {model_size} model snapshot found. '
                       'Use Developer download (or first-launch setup for Apex) to resume missing files. '
                       'Cached files are retained.')


def _release_locked(keep=None):
    for key in list(_CACHED_MODELS):
        if key==keep: continue
        model=_CACHED_MODELS.pop(key)
        try:
            unload=getattr(model.model,'unload_model',None)
            if unload: unload(to_cpu=False)
        except Exception as exc: log('Faster-Whisper',f'Native unload: {exc}','WARNING')
        del model
        log('Faster-Whisper',f'Released {key[0]} ({key[1]})')
    gc.collect()


def release_models():
    with _MODEL_LOCK: _release_locked()


def loaded_models():
    # Read without waiting for a slow native model load.
    return [dict(model=k[0],device=k[1],compute_type=k[2]) for k in list(_CACHED_MODELS)]


def _get_whisper_model(model_size: str = "hinglish-apex"):
    global _CUDA_WORKS, _CUDA_REASON
    cfg=settings()
    with _MODEL_LOCK:
        _stage('Checking installed model cache')
        try: local=cached_model_path(model_size)
        except Exception as e: raise RuntimeError(f'Faster-Whisper {model_size} is not available in the local cache. Download it in Developer → Model Manager. ({e})') from e
        configure_cuda_dlls()
        from faster_whisper import WhisperModel
        if cfg.device=='auto' and (model_size,'cpu','int8') in _CACHED_MODELS:
            return _CACHED_MODELS[(model_size,'cpu','int8')],'cpu'
        if cfg.device!='cpu':
            key=(model_size,'cuda','int8_float16')
            if key in _CACHED_MODELS:
                _stage('Reusing preloaded CUDA model'); return _CACHED_MODELS[key],'cuda'
            _release_locked(); check_ram(model_size)
            _stage('Checking CUDA runtime')
            if _CUDA_WORKS is None: _CUDA_WORKS,_CUDA_REASON=cuda_status()
            if _CUDA_WORKS:
                _stage('Checking available VRAM')
                enough,reason=check_vram(model_size); log('CUDA',reason)
                if not enough: log('CUDA','Estimated VRAM exceeds free memory; testing actual INT8/FP16 allocation','WARNING')
                if _CUDA_WORKS:
                    try:
                        _stage('Loading model into GPU memory')
                        _CACHED_MODELS[key]=WhisperModel(local,device='cuda',compute_type='int8_float16',local_files_only=True)
                        _stage('CUDA model loaded')
                        return _CACHED_MODELS[key],'cuda'
                    except Exception as e:
                        _CUDA_REASON=str(e)[:240]; log('CUDA',_CUDA_REASON,'WARNING'); _release_locked()
            if cfg.device=='cuda': raise RuntimeError('CUDA required: '+_CUDA_REASON)
            log('CUDA','Falling back to CPU: '+_CUDA_REASON,'WARNING')
        else: _CUDA_REASON=''
        cpu_key=(model_size,'cpu','int8')
        if cpu_key not in _CACHED_MODELS:
            _release_locked(); check_ram(model_size)
            _stage('Loading CPU model')
            _CACHED_MODELS[cpu_key]=WhisperModel(local,device='cpu',compute_type='int8',cpu_threads=cfg.cpu_threads,num_workers=1,local_files_only=True)
        return _CACHED_MODELS[cpu_key],'cpu'


def is_whisper_available() -> bool:
    try:
        try:
            configure_cuda_dlls()
        except OSError:
            pass  # The CUDA probe will report registration errors; CPU still works.
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _has_onnxruntime() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def transcribe_clip_range(
    media_path: Path,
    start: float,
    end: float,
    model_size: str = "hinglish-apex",
    *, fast: bool = False, recovery: bool = False, refresh: bool = False, progress=lambda done,total,device: None, check_cancel=lambda: None,
) -> tuple[str, list[WordTiming]]:
    """Transcribe [start, end] from media_path with word-level timestamps."""
    global _CUDA_WORKS, _CUDA_REASON
    check_cancel()
    stat=media_path.stat()
    key=hashlib.sha256(json.dumps(['asr-v425' if not recovery else 'asr-recovery-v433',fast,str(media_path.resolve()),stat.st_size,stat.st_mtime_ns,model_size,round(start,3),round(end,3)]).encode()).hexdigest()
    cache=DATA_DIR/'transcripts'/f'{key}.json'
    try:
        if refresh: raise FileNotFoundError('Fresh transcription requested')
        data=json.loads(cache.read_text(encoding='utf-8'))
        progress(end-start,end-start,'Cache')
        return data['text'],[WordTiming.model_validate(w) for w in data['words']]
    except (OSError,ValueError,KeyError,TypeError): pass
    use_vad = _has_onnxruntime()
    with tempfile.TemporaryDirectory(prefix="ytclip_asr_") as tmp:
        wav_path = Path(tmp) / "slice.wav"
        progress(0,end-start,'Extracting audio slice')
        _extract_wav_slice(media_path, start, end, wav_path,check_cancel)

        progress(0,end-start,'Checking installed model cache')
        def load_model():
            _STAGE.callback=lambda label: progress(0,end-start,label)
            try: return _get_whisper_model(model_size)
            finally: _STAGE.callback=None
        model, device = load_model()
        def infer(model, device):
            label = 'NVIDIA CUDA' if device == 'cuda' else 'CPU INT8' + (f' (CUDA unavailable: {_CUDA_REASON})' if _CUDA_REASON else '')
            progress(0,end-start,label)
            log('Faster-Whisper',f'Transcribing {end-start:.1f} seconds on {label}')
            kwargs = {"word_timestamps": True, "vad_filter": use_vad, "beam_size": 1 if fast else 5}
            # The upstream Apex fine-tune uses the English decoder tag for Roman Hinglish, not translation.
            if model_size == 'hinglish-apex': kwargs.update(language='en', task='transcribe', temperature=0.0)
            if use_vad: kwargs['vad_parameters']={'min_silence_duration_ms': 400}
            if fast or recovery: kwargs['condition_on_previous_text']=False
            if recovery: kwargs.update(beam_size=5, temperature=(0.0,0.2,0.4), compression_ratio_threshold=2.0, log_prob_threshold=-0.8)
            segments, _ = model.transcribe(str(wav_path), **kwargs)
            out=[]
            for seg in segments:
                check_cancel(); out.append(seg)
                progress(min(end-start,max(0,float(getattr(seg,'end',0)))),end-start,label)
            progress(end-start,end-start,label)
            log('Faster-Whisper',f'Finished {end-start:.1f}s window; {len(out)} speech segments')
            return out
        try:
            seg_list = infer(model,device)
        except Exception as e:
            check_cancel()
            if device != 'cuda': raise
            _CUDA_REASON=str(e)[:240]
            log('CUDA','Inference failed: '+_CUDA_REASON,'WARNING')
            release_models(); del model
            if settings().device=='cuda': raise
            previous_cuda=_CUDA_WORKS
            # Missing native runtime libraries indicate a global failure; OOM/model errors do not.
            runtime_failure=any(x in _CUDA_REASON.lower() for x in ("dll", "cudnn", "cublas", "driver version"))
            _CUDA_WORKS=False
            try:model, device = load_model()
            finally:_CUDA_WORKS=False if runtime_failure else previous_cuda
            seg_list = infer(model,device)

    check_cancel()
    words: list[WordTiming] = []
    texts: list[str] = []
    for seg in seg_list:
        txt = (seg.text or "").strip()
        if txt:
            texts.append(txt)
        for w in getattr(seg, "words", None) or []:
            token = (w.word or "").strip()
            if not token:
                continue
            words.append(
                WordTiming(
                    word=token,
                    start=round(start + float(w.start), 3),
                    end=round(start + float(w.end), 3),
                    probability=getattr(w, "probability", None),
                )
            )

    full_text = " ".join(texts).strip()
    try:
        cache.parent.mkdir(parents=True,exist_ok=True)
        tmp=cache.with_name(cache.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            tmp.write_text(json.dumps({'text':full_text,'words':[w.model_dump() for w in words]},ensure_ascii=False),encoding='utf-8')
            os.replace(tmp,cache)
        finally: tmp.unlink(missing_ok=True)
    except OSError: pass
    return full_text, words


def words_to_segments(words):
    result=[]; group=[]
    def flush():
        if group:
            result.append({'start':group[0].start,'end':group[-1].end,'text':' '.join(w.word for w in group),'words':[w.model_dump() for w in group]})
            group.clear()
    for word in words:
        if group and (word.start-group[-1].end>0.9 or word.start-group[0].start>12): flush()
        group.append(word)
        if word.word.endswith(('.', '?', '!', '।')): flush()
    flush(); return result


def transcribe_ranges(media_path, ranges, model_size, *, fast=False, refresh=False, check_cancel=lambda:None, progress=lambda done,total,device:None):
    """Process bounded ranges with aggregate media-time progress; each slice is cached."""
    total=sum(b-a for a,b in ranges); done=0.; result=[]
    budget=settings().ram_gib
    chunk=90 if fast else 180
    if budget: chunk=min(chunk,max(30,budget*30))
    for a,b in ranges:
        start=a
        while start<b-1e-6:
            check_cancel(); end=min(b,start+chunk)
            _,words=transcribe_clip_range(media_path,start,end,model_size,fast=fast,check_cancel=check_cancel,
                progress=lambda p,t,d:progress(done+p,total,d), **({"refresh":True} if refresh else {}))
            result.extend(words_to_segments(words)); done+=end-start; start=end
    return result


def transcribe_source(media_path: Path, duration: float, model_size: str, check_cancel=lambda: None, progress=lambda p: None) -> list[dict]:
    return transcribe_ranges(media_path,[(0.,duration)],model_size,check_cancel=check_cancel,
                            progress=lambda done,total,device:progress(done/max(total,.001)))
