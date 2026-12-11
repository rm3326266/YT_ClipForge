from __future__ import annotations
import math, queue, subprocess, tempfile, threading, time
from app.process_utils import quiet_process_options
from pathlib import Path
import numpy as np
from app.config import get_ffmpeg_exe


def compute_audio_energy_curve(media_path: Path, duration: float, bin_seconds: float = 1.0,
                               progress=lambda done,total: None, check_cancel=lambda: None) -> list[float]:
    """Decode only audio once; compute RMS in bounded blocks with live progress."""
    rate = 8000
    size = max(1, int(rate * bin_seconds))
    expected = max(1, math.ceil(duration/bin_seconds))
    rms = []
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen([get_ffmpeg_exe(), '-nostdin','-v','error','-i',str(media_path),
            '-map','0:a:0','-vn','-sn','-dn','-ac','1','-ar',str(rate),'-f','s16le','pipe:1'],
            stdout=subprocess.PIPE, stderr=errors, **quiet_process_options())
        blocks = queue.Queue(maxsize=4)
        stop = threading.Event()
        def reader():
            try:
                while not stop.is_set():
                    block = proc.stdout.read(size*2*4)
                    while not stop.is_set():
                        try: blocks.put(block, timeout=.2); break
                        except queue.Full: pass
                    if not block: break
            finally: pass
        thread = threading.Thread(target=reader,daemon=True); thread.start()
        started = last_report = last_data = time.monotonic()
        try:
            progress(0,duration)
            while True:
                check_cancel()
                try: block = blocks.get(timeout=.25)
                except queue.Empty:
                    if time.monotonic()-last_data>90: raise RuntimeError('Audio decoder stopped producing data for 90 seconds.')
                    continue
                if not block: break
                last_data=time.monotonic()
                a=np.frombuffer(block[:len(block)//2*2],dtype='<i2').astype(np.float32)
                full=len(a)//size
                if full:
                    matrix=a[:full*size].reshape(-1,size)
                    rms.extend(np.sqrt(np.mean(matrix*matrix,axis=1)).tolist())
                if len(a)>full*size:
                    tail=a[full*size:]; rms.append(float(np.sqrt(np.mean(tail*tail))))
                if last_data-last_report>=.5:
                    progress(min(duration,len(rms)*bin_seconds),duration); last_report=last_data
            code=proc.wait(timeout=10)
            if code:
                errors.seek(0); detail=errors.read().decode(errors='replace').strip()
                if 'matches no streams' in detail or 'does not contain any stream' in detail:
                    progress(duration,duration); return [0.0]*expected
                raise RuntimeError('Audio decode failed: '+detail[-500:])
        finally:
            stop.set()
            if proc.poll() is None: proc.kill()
            proc.wait(); thread.join(timeout=2)
            proc.stdout.close()
    progress(duration,duration)
    if not rms: return [0.0]*expected
    lo, hi=np.percentile(rms,[10,97]); values=np.clip((np.asarray(rms)-lo)/max(hi-lo,1e-6),0,1).tolist()
    return (values+[0.0]*max(0,expected-len(values)))[:expected]
