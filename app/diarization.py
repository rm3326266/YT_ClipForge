"""Optional local pyannote diarization; never sends source media to a service."""
from __future__ import annotations
import atexit, json, os, subprocess, sys, tempfile, time, threading, uuid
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


# A persistent isolated child can be preloaded and reused, then explicitly released.
_LOCK=threading.RLock()
_PROCESS=None
_TEMP=None
_MODEL=None


def loaded():
    if not _LOCK.acquire(blocking=False):return False
    try:return _PROCESS is not None and _PROCESS.poll() is None and (Path(_TEMP.name)/'ready').is_file()
    finally:_LOCK.release()


def release():
    global _PROCESS,_TEMP,_MODEL
    with _LOCK:
        if _PROCESS is not None:
            if _PROCESS.poll() is None:
                _PROCESS.terminate()
                try:_PROCESS.wait(timeout=5)
                except subprocess.TimeoutExpired:_PROCESS.kill();_PROCESS.wait()
            if _PROCESS.stdin:_PROCESS.stdin.close()
        _PROCESS=None;_MODEL=None
        if _TEMP is not None:_TEMP.cleanup();_TEMP=None

atexit.register(release)


def _wait_file(path,check_cancel,timeout):
    start=time.monotonic()
    while not path.is_file():
        check_cancel()
        if _PROCESS.poll() is not None:
            detail=(Path(_TEMP.name)/'errors.txt').read_text(errors='replace')[-800:]
            raise RuntimeError('Speaker worker stopped: '+detail)
        if time.monotonic()-start>timeout:raise TimeoutError('Speaker worker timed out')
        time.sleep(.2)
    check_cancel()


def preload(check_cancel=lambda:None):
    global _PROCESS,_TEMP,_MODEL
    from app.advanced_models import speaker_path,speaker_python,speaker_dir
    model=speaker_path()
    if not model:raise RuntimeError('Open Developer → AI model manager and install/download Community-1 first.')
    model=str(Path(model).resolve())
    with _LOCK:
        if loaded() and _MODEL==model:return
        release()
        try:
            _TEMP=tempfile.TemporaryDirectory(prefix='clipforge-speaker-')
            root=Path(_TEMP.name); _MODEL=model
            py=str(speaker_python()) if Path(model)==speaker_dir().resolve() and speaker_python().is_file() else sys.executable
            with (root/'errors.txt').open('wb') as errors:
                _PROCESS=subprocess.Popen([py,'-u','-m','app.diarization','--serve',model,str(root)],stdin=subprocess.PIPE,stdout=errors,stderr=errors,encoding='utf-8',**quiet_process_options())
            _wait_file(root/'ready',check_cancel,300)
        except BaseException:release();raise


def diarize(path,duration,check_cancel=lambda:None):
    from app.transcriber import _extract_wav_slice
    with _LOCK:
        try:
            preload(check_cancel)
            with tempfile.TemporaryDirectory() as temp:
                wav=Path(temp)/'source.wav'; output=Path(temp)/'turns.json'
                _extract_wav_slice(Path(path),0,duration,wav,check_cancel=check_cancel)
                _PROCESS.stdin.write(json.dumps({'wav':str(wav),'output':str(output)})+'\n');_PROCESS.stdin.flush()
                _wait_file(output,check_cancel,max(300,duration*10))
                return json.loads(output.read_text(encoding='utf-8'))
        except BaseException:release();raise


def _load(model):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['PYANNOTE_METRICS_ENABLED']='0'
    import torch
    from pyannote.audio import Pipeline
    pipeline=Pipeline.from_pretrained(model)
    if pipeline is None:raise RuntimeError('Unable to load local pyannote pipeline')
    pipeline.to(torch.device('cpu'))
    return pipeline


def _infer(pipeline,wav,output):
    import wave
    import numpy as np
    import torch
    with wave.open(str(wav),'rb') as f:
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    result=pipeline({'waveform':torch.from_numpy(audio).unsqueeze(0),'sample_rate':16000})
    annotation=getattr(result,'exclusive_speaker_diarization',None)
    if annotation is None:annotation=getattr(result,'speaker_diarization',result)
    turns=[(float(turn.start),float(turn.end),str(label)) for turn,_,label in annotation.itertracks(yield_label=True)]
    out=Path(output); tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(turns),encoding='utf-8');os.replace(tmp,out)


def _serve(model,root):
    pipeline=_load(model)
    (Path(root)/'ready').write_text('ok',encoding='utf-8')
    for line in sys.stdin:
        req=json.loads(line);_infer(pipeline,req['wav'],req['output'])


if __name__=='__main__':
    if sys.argv[1]=='--serve':_serve(*sys.argv[2:])
    else:_infer(_load(sys.argv[2]),sys.argv[1],sys.argv[3])
