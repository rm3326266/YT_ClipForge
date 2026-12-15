"""Optional local pyannote diarization; never sends source media to a service."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time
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


def diarize(path,duration,check_cancel=lambda:None):
    model=os.getenv('CLIPFORGE_DIARIZATION_MODEL','').strip()
    if not model or not Path(model).exists(): raise RuntimeError('Set CLIPFORGE_DIARIZATION_MODEL to a local pyannote community-1 model directory (see guide).')
    # Isolate torch/pyannote from CTranslate2 and make cancellation terminate inference.
    from app.transcriber import _extract_wav_slice
    with tempfile.TemporaryDirectory() as temp:
        wav=Path(temp)/"source.wav"
        _extract_wav_slice(Path(path),0,duration,wav,check_cancel=check_cancel)
        output=Path(temp)/'turns.json'; errors=Path(temp)/'errors.txt'
        with errors.open('wb') as log:
            proc=subprocess.Popen([sys.executable,'-m','app.diarization',str(wav),str(Path(model).resolve()),str(output)],stdout=log,stderr=log,**quiet_process_options())
            try:
                while proc.poll() is None:
                    check_cancel(); time.sleep(.25)
                check_cancel()
                if proc.returncode: raise RuntimeError('Diarization failed: '+errors.read_text(errors='replace')[-600:])
                return json.loads(output.read_text(encoding='utf-8'))
            finally:
                if proc.poll() is None: proc.kill(); proc.wait()


def _worker(wav,model,output):
    import wave
    import numpy as np
    # Do not allow model downloads or telemetry during inference.
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['PYANNOTE_METRICS_ENABLED']='0'
    import torch
    from pyannote.audio import Pipeline
    with wave.open(str(wav),'rb') as f:
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    pipeline=Pipeline.from_pretrained(model)
    if pipeline is None: raise RuntimeError('Unable to load local pyannote pipeline')
    pipeline.to(torch.device('cpu'))
    result=pipeline({'waveform':torch.from_numpy(audio).unsqueeze(0),'sample_rate':16000})
    annotation=getattr(result,'exclusive_speaker_diarization',None)
    if annotation is None: annotation=getattr(result,'speaker_diarization',result)
    turns=[(float(turn.start),float(turn.end),str(label)) for turn,_,label in annotation.itertracks(yield_label=True)]
    Path(output).write_text(json.dumps(turns),encoding='utf-8')

if __name__=='__main__': _worker(*sys.argv[1:])
