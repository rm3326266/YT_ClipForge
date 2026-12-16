"""Inspect the active interpreter; repair only explicitly approved distributions.
Never uninstall first or change CUDA/PyTorch wheels using generic pip upgrades.
"""
from importlib import metadata
import json
import subprocess
import sys
from packaging.specifiers import SpecifierSet
from packaging.version import Version, InvalidVersion
from app.process_utils import quiet_process_options
from app.dev_settings import log

# Existing requirements/setup.bat remain the authority for native dependency versions.
PACKAGES = {
    'yt-dlp': '>=2025.1.1', 'faster-whisper': '==1.2.1', 'av': '==18.1.1',
    'ctranslate2': '', 'imageio-ffmpeg': '>=0.5.1', 'huggingface-hub': '',
    'onnxruntime': '', 'numpy': '>=2.1,<3', 'opencv-python-headless': '>=4.10,<5',
    'fastapi': '>=0.115,<1', 'uvicorn': '>=0.32,<1', 'pydantic': '>=2.9,<3',
    'pywebview': '>=5.3', 'python-multipart': '>=0.0.12',
    'torch': '', 'torchaudio': '', 'pyannote.audio': '==4.2.0',
    'nvidia-cublas-cu12': '==12.9.2.10', 'nvidia-cudnn-cu12': '==9.29.0.40',
    'nvidia-cuda-runtime-cu12': '==12.9.79',
}
REPAIRABLE = {'yt-dlp','faster-whisper','av','ctranslate2','imageio-ffmpeg','huggingface-hub','onnxruntime'}
_latest = {}
_restart_required = False

def restart_required(): return _restart_required

def installed(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None

def inventory():
    rows=[]
    for name, requirement in PACKAGES.items():
        version=installed(name)
        try: compatible=bool(version and (not requirement or Version(version) in SpecifierSet(requirement)))
        except InvalidVersion: compatible=False
        latest=_latest.get(name)
        rows.append(dict(name=name,version=version,requirement=requirement,compatible=compatible,latest=latest,
                         repairable=name in REPAIRABLE, optional=name in {'torch','torchaudio','pyannote.audio'} or name.startswith('nvidia-')))
    return rows

def hints(logs):
    result={}
    for row in logs:
        text=row.get('message','').lower()
        if (('http 403' in text or 'http error 403' in text) and any(word in text for word in ('youtube','yt-dlp','media request'))) or ('yt-dlp' in text and 'failed' in text):
            result['yt-dlp']='Downloader error detected. Check/update yt-dlp; HTTP 403 can also be a service-side refusal. Use authorized cached/local media.'
        for module,package in [('yt_dlp','yt-dlp'),('faster_whisper','faster-whisper'),('av','av'),('ctranslate2','ctranslate2'),('imageio_ffmpeg','imageio-ffmpeg'),('huggingface_hub','huggingface-hub'),('onnxruntime','onnxruntime')]:
            if f"no module named '{module}'" in text or f'no module named "{module}"' in text:
                result[package]=f'Missing Python module {module}. Check or repair the named package.'
    return result

def check_updates():
    global _latest
    # Explicit online check. PyPI versions for CUDA/Torch are not upgrade recommendations.
    result=subprocess.run([sys.executable,'-m','pip','--disable-pip-version-check','list','--outdated','--format=json'],capture_output=True,text=True,timeout=180,check=True,**quiet_process_options())
    _latest={r['name'].lower().replace('_','-'):r['latest_version'] for r in json.loads(result.stdout) if r['name'].lower().replace('_','-') in REPAIRABLE}
    log('Dependencies','Online version check complete; pinned packages remain pinned.')

def repair_command(name,force=False):
    if sys.prefix==sys.base_prefix: raise ValueError('Launch ClipForge using its .venv before repairing packages.')
    if name not in REPAIRABLE: raise ValueError('Package is not eligible for generic repair; use setup.bat or the dedicated GPU repair.')
    version=installed(name); requirement=PACKAGES[name]
    upgrade=name=='yt-dlp' or bool(requirement and not requirement.startswith('==') and (not version or Version(version) not in SpecifierSet(requirement)))
    if upgrade or requirement.startswith('=='): target=name+requirement
    elif version: target=name+'=='+version
    else: raise ValueError('No verified existing version. Run setup.bat to resolve compatible dependencies.')
    # No standalone uninstall. pip replaces the old distribution after resolving the wheel.
    cmd=[sys.executable,'-m','pip','--disable-pip-version-check','install','--no-deps']
    if upgrade:cmd.append('--upgrade')
    if force or name!='yt-dlp':cmd.append('--force-reinstall')
    return cmd+[target]

def repair(name,force,run):
    global _restart_required
    cmd=repair_command(name,force)
    # Once mutation starts, even a failed installation requires a process restart.
    _restart_required=True
    log('Dependencies',f'Repairing {name}; current version {installed(name) or "missing"}.')
    run(cmd,900,'Dependency repair')
    run([sys.executable,'-m','pip','check'],120,'Dependency validation')
    log('Dependencies','Repair finished. Restart ClipForge before using repaired modules.')
