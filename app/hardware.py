"""Probe actual encoding, not merely FFmpeg's advertised capabilities."""
from functools import lru_cache
import subprocess, time, threading, os
from app.process_utils import quiet_process_options
from app.config import get_ffmpeg_exe

_LOCK=threading.RLock()
_FAILED=set()

def codec_args(encoder, preset='balanced'):
    quality={'fast':25,'balanced':22,'quality':19}[preset]
    if encoder=='h264_nvenc': return ['-c:v',encoder,'-preset','p2' if preset=='fast' else 'p4','-rc','vbr','-cq',str(quality),'-b:v','0']
    if encoder=='h264_qsv': return ['-c:v',encoder,'-preset','veryfast' if preset=='fast' else 'fast','-global_quality',str(quality)]
    return ['-c:v','libx264','-preset',{'fast':'ultrafast','balanced':'veryfast','quality':'fast'}[preset],'-crf',str(quality)]

@lru_cache(maxsize=4)
def benchmark(exe):
    results={}
    for enc in ('libx264','h264_qsv','h264_nvenc'):
        cmd=[exe,'-hide_banner','-loglevel','error','-nostdin','-f','lavfi','-i','testsrc2=size=1080x1920:rate=30','-t','2',*codec_args(enc),'-f','null','-']
        t=time.monotonic()
        try:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=15,**quiet_process_options())
            results[enc]={'ok':r.returncode==0,'speed':round(2/max(.001,time.monotonic()-t),2) if r.returncode==0 else 0,'error':r.stderr.strip()[:4000] if r.returncode else ''}
        except (OSError,subprocess.TimeoutExpired) as e: results[enc]={'ok':False,'speed':0,'error':str(e)}
    return results

def available_encoders(exe=None):
    with _LOCK:
        return {k:{**v,'ok':v['ok'] and k not in _FAILED} for k,v in benchmark(exe or get_ffmpeg_exe()).items()}

def encoder_order(exe, preference, allow_nvenc=True):
    if preference=='cpu': return ['libx264']
    results=available_encoders(exe)
    names=[k for k,v in results.items() if v['ok'] and (allow_nvenc or k!='h264_nvenc')]
    names.sort(key=lambda k:results[k]['speed'],reverse=True)
    preferred={'intel':'h264_qsv','nvidia':'h264_nvenc'}.get(preference)
    if preferred in names: names.remove(preferred); names.insert(0,preferred)
    if 'libx264' not in names: names.append('libx264')
    return names

def mark_failed(encoder):
    if encoder!='libx264':
        with _LOCK: _FAILED.add(encoder)

def filter_threads():
    from app.dev_settings import settings
    return max(1,min(8,settings().cpu_threads))
