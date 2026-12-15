"""Optional local pyannote diarization; never sends source media to a service."""
from __future__ import annotations
import atexit, json, os, subprocess, sys, tempfile, time, threading, uuid, math
from pathlib import Path
from app.process_utils import quiet_process_options


def speaker_for(start,end,turns):
    scores={}
    for a,b,label in turns:
        overlap=max(0,min(end,b)-max(start,a))
        if overlap: scores[label]=scores.get(label,0)+overlap
    return max(scores,key=scores.get) if scores else None


def label_segments(captions,turns):
    # Split timestamped words at speaker changes; source captions without words
    # receive the dominant overlapping speaker instead.
    result=[]
    for seg in captions:
        words=seg.get('words') or []
        if not words:
            result.append({**seg,'speaker':speaker_for(seg['start'],seg['end'],turns)}); continue
        group=[]; label=None
        def flush():
            if group: result.append({**seg,'start':group[0]['start'],'end':group[-1]['end'],'text':' '.join(w['word'] for w in group),'words':list(group),'speaker':label})
        for w in words:
            current=speaker_for(w['start'],w['end'],turns)
            if group and label!=current: flush(); group=[]
            label=current; group.append(w)
        flush()
    return result


# The separate process owns PyTorch (from the main .venv) and can be killed even during native inference.
_LOCK=threading.RLock()
_PROCESS=None
_TEMP=None
_MODEL=None
_DEVICE=''


def loaded():
    if not _LOCK.acquire(blocking=False): return False
    try: return _PROCESS is not None and _PROCESS.poll() is None and (Path(_TEMP.name)/'ready').is_file()
    finally: _LOCK.release()


def loaded_device(): return _DEVICE


def release():
    global _PROCESS,_TEMP,_MODEL,_DEVICE
    with _LOCK:
        if _PROCESS is not None:
            if _PROCESS.poll() is None:
                _PROCESS.terminate()
                try: _PROCESS.wait(timeout=5)
                except subprocess.TimeoutExpired: _PROCESS.kill(); _PROCESS.wait()
            if _PROCESS.stdin: _PROCESS.stdin.close()
        _PROCESS=None; _MODEL=None; _DEVICE=''
        if _TEMP is not None: _TEMP.cleanup(); _TEMP=None

atexit.register(release)


def _atomic_json(path,data):
    path=Path(path); tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(data),encoding='utf-8'); os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)


def _wait_file(path,check_cancel,timeout,progress_path=None,progress=lambda data:None):
    last=time.monotonic(); previous=None
    while not path.is_file():
        check_cancel()
        if _PROCESS.poll() is not None:
            detail=(Path(_TEMP.name)/'errors.txt').read_text(errors='replace')[-1000:]
            raise RuntimeError('Speaker worker stopped: '+detail)
        if progress_path and progress_path.is_file():
            try: data=json.loads(progress_path.read_text(encoding='utf-8'))
            except (OSError,ValueError): data=None
            if data is not None and data!=previous:
                previous=data; last=time.monotonic(); progress(data)
        if time.monotonic()-last>timeout: raise TimeoutError(f'Speaker worker reported no progress for {timeout}s; retry or choose another device.')
        time.sleep(.2)
    check_cancel()


def preload(check_cancel=lambda:None,device=None):
    global _PROCESS,_TEMP,_MODEL,_DEVICE
    from app.advanced_models import speaker_path,speaker_python,speaker_dir
    from app.dev_settings import settings
    cfg=settings(); device=device or cfg.speaker_device
    model=speaker_path()
    if not model: raise RuntimeError('Open Developer → AI model manager and install/download Community-1 first.')
    model=str(Path(model).resolve())
    with _LOCK:
        if loaded() and _MODEL==(model,device): return _DEVICE
        release()
        try:
            _TEMP=tempfile.TemporaryDirectory(prefix='clipforge-speaker-')
            root=Path(_TEMP.name); _MODEL=(model,device)
            py=str(speaker_python()) if Path(model)==speaker_dir().resolve() and speaker_python().is_file() else sys.executable
            env={**os.environ,'CLIPFORGE_SPEAKER_DEVICE':device,'CLIPFORGE_SPEAKER_THREADS':str(cfg.cpu_threads)}
            with (root/'errors.txt').open('wb') as errors:
                _PROCESS=subprocess.Popen([py,'-u','-m','app.diarization','--serve',model,str(root)],stdin=subprocess.PIPE,stdout=errors,stderr=errors,encoding='utf-8',env=env,**quiet_process_options())
            _wait_file(root/'ready',check_cancel,cfg.speaker_timeout)
            _DEVICE=(root/'ready').read_text(encoding='utf-8')
            return _DEVICE
        except BaseException: release(); raise


def cache_key(path,duration,model,count,ranges=None):
    import hashlib
    p=Path(path); st=p.stat(); m=Path(model)
    files=[(str(f.relative_to(m)),f.stat().st_size,f.stat().st_mtime_ns) for f in sorted(m.rglob('*')) if f.is_file() and '.cache' not in f.parts] if m.is_dir() else [(str(m),m.stat().st_size,m.stat().st_mtime_ns)]
    data=[str(p.resolve()),st.st_size,st.st_mtime_ns,duration,str(m.resolve()),files,count,'speaker-v2']
    if ranges is not None: data.append(ranges)
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def valid_turns(turns,duration):
    return isinstance(turns,list) and all(isinstance(t,(tuple,list)) and len(t)==3 and type(t[0]) in (int,float) and type(t[1]) in (int,float) and math.isfinite(t[0]) and math.isfinite(t[1]) and 0<=t[0]<t[1]<=duration+1 and isinstance(t[2],str) for t in turns)


def diarize(path,duration,check_cancel=lambda:None,*,progress=lambda data:None,num_speakers=None,ranges=None):
    from app.transcriber import _extract_wav_slice
    from app.advanced_models import speaker_path
    from app.dev_settings import settings,log
    from app.config import DATA_DIR
    cfg=settings(); model=speaker_path()
    if not model: raise RuntimeError('Install and download Community-1 in Developer first.')
    key=cache_key(path,duration,model,num_speakers,ranges); cache=DATA_DIR/'speaker-cache'/f'{key}.json'
    check_cancel()
    if cfg.speaker_cache and cache.is_file():
        try: turns=json.loads(cache.read_text(encoding='utf-8'))
        except (OSError,ValueError): turns=None
        if valid_turns(turns,duration):
            progress(dict(stage='Cached speaker results',device='Cache',completed=1,total=1)); return turns
    with _LOCK:
        with tempfile.TemporaryDirectory() as temp:
            wav=Path(temp)/'source.wav'; output=Path(temp)/'turns.json'; metrics=Path(temp)/'progress.json'
            progress(dict(stage='Preparing speaker audio',device='CPU · FFmpeg'))
            mapping=[]; input_duration=duration
            if ranges is None:
                _extract_wav_slice(Path(path),0,duration,wav,check_cancel=check_cancel)
            else:
                # One inference over concatenated accepted audio keeps speaker labels consistent.
                import wave
                cursor=0; gap=16000
                with wave.open(str(wav),'wb') as out:
                    out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000)
                    for idx,(a,b) in enumerate(ranges):
                        check_cancel(); chunk=Path(temp)/'chunk.wav'
                        _extract_wav_slice(Path(path),a,b,chunk,check_cancel=check_cancel)
                        with wave.open(str(chunk),'rb') as f:
                            frames=f.readframes(f.getnframes()); count=len(frames)//2
                        out.writeframes(frames); mapping.append((cursor/16000,(cursor+count)/16000,a,b)); cursor+=count
                        if idx+1<len(ranges): out.writeframes(b'\0'*(gap*2)); cursor+=gap
                        progress(dict(stage='Preparing accepted audio',device='CPU · FFmpeg',completed=idx+1,total=len(ranges)))
                input_duration=cursor/16000
            def attempt(device):
                progress(dict(stage='Loading speaker model',device=device.upper()))
                actual=preload(check_cancel,device)
                if device=='auto' and actual.startswith('CPU'): log('Speaker',actual,'WARNING')
                progress(dict(stage='Starting speaker inference',device=actual))
                _PROCESS.stdin.write(json.dumps({'wav':str(wav),'output':str(output),'progress':str(metrics),'num_speakers':num_speakers})+'\n'); _PROCESS.stdin.flush()
                _wait_file(output,check_cancel,cfg.speaker_timeout,metrics,progress)
                return json.loads(output.read_text(encoding='utf-8'))
            try:
                try: turns=attempt(cfg.speaker_device)
                except RuntimeError as exc:
                    # Explicit CPU selection or forced CUDA must not silently switch.
                    check_cancel()
                    if cfg.speaker_device!='auto' or 'cuda' not in str(exc).lower(): raise
                    log('Speaker','CUDA attempt failed; retrying on CPU: '+str(exc),'WARNING')
                    release(); metrics.unlink(missing_ok=True); output.unlink(missing_ok=True)
                    turns=attempt('cpu')
                check_cancel()
                if not valid_turns(turns,input_duration): raise RuntimeError("Invalid speaker timestamps returned by model")
                if ranges is not None:
                    turns=[(a+max(0,t0-x),min(b,a+min(y,t1)-x),label) for t0,t1,label in turns for x,y,a,b in mapping if min(y,t1)>max(x,t0) and min(b,a+min(y,t1)-x)>a+max(0,t0-x)]
                    if not valid_turns(turns,duration): raise RuntimeError('Invalid remapped speaker timestamps')
                if cfg.speaker_cache:
                    cache.parent.mkdir(parents=True,exist_ok=True); _atomic_json(cache,turns)
                return turns
            except BaseException: release(); raise


def _load(model):
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['PYANNOTE_METRICS_ENABLED']='0'
    import torch
    from pyannote.audio import Pipeline
    torch.set_num_threads(max(1,int(os.getenv('CLIPFORGE_SPEAKER_THREADS','4'))))
    requested=os.getenv('CLIPFORGE_SPEAKER_DEVICE','auto')
    device='cpu'; fallback=''
    if requested!='cpu':
        try:
            if not torch.cuda.is_available(): raise RuntimeError('CUDA-enabled PyTorch or NVIDIA driver unavailable')
            torch.ones(1,device='cuda'); torch.cuda.synchronize()
            device='cuda'
        except Exception as exc:
            if requested=='cuda': raise RuntimeError('CUDA probe failed: '+str(exc)) from exc
            fallback=str(exc); print('CUDA unavailable; CPU fallback: '+fallback,file=sys.stderr,flush=True)
    pipeline=Pipeline.from_pretrained(model)
    if pipeline is None: raise RuntimeError('Unable to load local pyannote pipeline')
    try: pipeline.to(torch.device(device))
    except Exception as exc: raise RuntimeError(device+' model placement failed: '+str(exc)) from exc
    pipeline._clipforge_device=('NVIDIA CUDA · '+torch.cuda.get_device_name(0)) if device=='cuda' else ('CPU · pyannote (CUDA unavailable: '+fallback[:200]+')' if requested=='auto' else 'CPU · pyannote')
    return pipeline


def _infer(pipeline,wav,output,progress=None,num_speakers=None):
    import wave
    import numpy as np
    import torch
    with wave.open(str(wav),'rb') as f:
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    def hook(step_name,step_artifact=None,file=None,total=None,completed=None):
        if progress:
            _atomic_json(progress,dict(stage=str(step_name),device=pipeline._clipforge_device,completed=int(completed) if completed is not None else 1,total=int(total) if total is not None else 1))
    kwargs={'hook':hook}
    if num_speakers: kwargs['num_speakers']=num_speakers
    try: result=pipeline({'waveform':torch.from_numpy(audio).unsqueeze(0),'sample_rate':16000},**kwargs)
    except Exception as exc: raise RuntimeError(pipeline._clipforge_device+' inference failed: '+str(exc)) from exc
    annotation=getattr(result,'exclusive_speaker_diarization',None)
    if annotation is None: annotation=getattr(result,'speaker_diarization',result)
    turns=[(float(turn.start),float(turn.end),str(label)) for turn,_,label in annotation.itertracks(yield_label=True)]
    _atomic_json(output,turns)


def _serve(model,root):
    pipeline=_load(model)
    ready=Path(root)/'ready'; tmp=ready.with_suffix('.tmp'); tmp.write_text(str(getattr(pipeline,'_clipforge_device','CPU · pyannote')),encoding='utf-8'); os.replace(tmp,ready)
    for line in sys.stdin:
        req=json.loads(line); _infer(pipeline,req['wav'],req['output'],req.get('progress'),req.get('num_speakers'))


if __name__=='__main__':
    if sys.argv[1]=='--serve': _serve(*sys.argv[2:])
    else: _infer(_load(sys.argv[2]),sys.argv[1],sys.argv[3])
