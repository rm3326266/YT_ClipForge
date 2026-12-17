"""Local developer preferences and bounded in-memory diagnostic log."""
from __future__ import annotations
import collections, ctypes, json, os, re, threading, time, subprocess, uuid
from typing import Literal
from pydantic import BaseModel, Field
from app.worker_models import DEFAULT_ROLES, AI_MODELS
WorkerModel = Literal['qwen3.5:0.8b','qwen3:1.7b','qwen3:4b-instruct-2507-q4_K_M','qwen3.5:4b']
from app.config import DATA_DIR
from app.process_utils import quiet_process_options

MODELS = ('hinglish-apex','large-v3-turbo')
MODEL_REPOS = {'large-v3-turbo':'mobiuslabsgmbh/faster-whisper-large-v3-turbo','hinglish-apex':'abhayhadez/anchor-hinglish-apex-ct2'}
DEFAULT_MODEL = 'hinglish-apex'
CORES = os.cpu_count() or 4
class DeveloperSettings(BaseModel):
    cpu_threads: int = Field(default=max(1,min(8,CORES*2//3)),ge=1,le=CORES)
    ram_gib: int = Field(default=0,ge=0,le=256) # zero: automatic
    device: Literal['auto','cuda','cpu']='auto'
    encoder: Literal['auto','cpu','intel','nvidia']='auto'
    model: Literal['hinglish-apex','large-v3-turbo']='hinglish-apex'
    preload_on_start: bool=False
    release_after_job: bool=True
    speaker_device: Literal['auto','cuda','cpu']='auto'
    speaker_timeout: int=Field(default=300,ge=60,le=1800)
    speaker_cache: bool=True
    ad_model: WorkerModel=DEFAULT_ROLES['ads']
    summary_model: WorkerModel=DEFAULT_ROLES['summary']
    topic_model: WorkerModel=DEFAULT_ROLES['topics']
    editor_model: WorkerModel=DEFAULT_ROLES['editor']
    advanced_fallback: bool=False

    def worker_roles(self):
        return {'ads':self.ad_model,'summary':self.summary_model,'topics':self.topic_model,'editor':self.editor_model}

_LOCK=threading.RLock()
_LOG=collections.deque(maxlen=1500)
_SEQ=0
_STATE=DeveloperSettings()
def load_settings(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('model') not in MODELS:
        data['model']='large-v3-turbo' if data.get('model')=='turbo' else DEFAULT_MODEL
    return DeveloperSettings.model_validate(data)

try: _STATE=load_settings(DATA_DIR/'developer.json')
except (OSError, ValueError): pass

def settings():
    with _LOCK: return _STATE.model_copy()

def save_settings(value):
    global _STATE
    with _LOCK:
        path=DATA_DIR/'developer.json'; path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(uuid.uuid4().hex+'.tmp')
        try: tmp.write_text(value.model_dump_json(indent=2),encoding='utf-8'); os.replace(tmp,path)
        finally: tmp.unlink(missing_ok=True)
        _STATE=value.model_copy()
    log('Settings','Resource preferences saved')

def log(source, message, level='INFO'):
    global _SEQ
    msg=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',str(message))
    msg=re.sub(r'https?://\S+','[URL redacted]',msg)
    msg=re.sub(r'(?i)(bearer\s+|hf_)[a-z0-9_-]+','[credential redacted]',msg)
    with _LOCK:
        _SEQ+=1; _LOG.append(dict(id=_SEQ,time=time.strftime('%H:%M:%S'),source=str(source),level=level,message=msg[:3000]))

def logs(after=0):
    with _LOCK: return [r.copy() for r in _LOG if r['id']>after]

def memory_info():
    try:
        if os.name=='nt':
            class MEM(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
            m=MEM(); m.length=ctypes.sizeof(m)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): raise OSError('RAM query failed')
            return {'total_gib':round(m.total/1024**3,2),'available_gib':round(m.available/1024**3,2)}
        info={}
        for line in open('/proc/meminfo',encoding='utf-8'):
            k,v=line.split(':',1); info[k]=int(v.split()[0])
        return {'total_gib':round(info['MemTotal']/1024**2,2),'available_gib':round(info['MemAvailable']/1024**2,2)}
    except Exception: return {'total_gib':None,'available_gib':None}

def gpu_info():
    try:
        cmd=['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits']
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=5,**quiet_process_options())
        if r.returncode: raise RuntimeError(r.stderr.strip() or r.stdout.strip())
        out=[]
        for line in r.stdout.splitlines():
            idx,name,total,free,used,util=[x.strip() for x in line.split(',')]
            out.append(dict(index=int(idx),name=name,total_mib=int(total),free_mib=int(free),used_mib=int(used),utilization=int(util) if util.isdigit() else None))
        return {'devices':out,'error':''}
    except Exception as e: return {'devices':[],'error':str(e)[:500]}

# Conservative estimates for model admission, not measured allocation or hard limits.
VRAM_EST={'large-v3-turbo':2500,'hinglish-apex':2500}
RAM_EST={'large-v3-turbo':5,'hinglish-apex':5}

def check_ram(model):
    budget=settings().ram_gib; available=memory_info()['available_gib']; need=RAM_EST[model]
    if budget and budget<need: raise RuntimeError(f'{model} estimated RAM requirement is {need} GiB; increase Developer RAM budget or choose a smaller model.')
    if available is not None and available<need: raise RuntimeError(f'Available system RAM ({available} GiB) is below estimated model requirement ({need} GiB).')

def check_vram(model):
    gpu=gpu_info(); devices=gpu['devices']; need=VRAM_EST[model]
    if not devices: return True,'VRAM unavailable via NVIDIA-SMI; actual CUDA allocation will be tested'
    # CTranslate2 uses CUDA device 0 by default. CUDA_VISIBLE_DEVICES may remap it.
    if os.getenv('CUDA_VISIBLE_DEVICES'): return True,'CUDA device mapping overridden; VRAM estimate not used'
    free=devices[0]['free_mib']
    return free>=need,f'{devices[0]["name"]}: {free} MiB free; estimated {need} MiB needed for {model}'


def install_library_logs():
    import logging
    class DrawerHandler(logging.Handler):
        def emit(self, record):
            try: log(record.name,record.getMessage(),record.levelname)
            except Exception: pass
    for name in ('faster_whisper','huggingface_hub'):
        logger=logging.getLogger(name)
        if not any(getattr(h,'clipforge_drawer',False) for h in logger.handlers):
            handler=DrawerHandler();handler.clipforge_drawer=True; logger.addHandler(handler);logger.setLevel(logging.INFO)
