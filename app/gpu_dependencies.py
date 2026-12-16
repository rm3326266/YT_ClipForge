"""Windows NVIDIA wheel inventory and explicit, allowlisted repair commands."""
from __future__ import annotations
import importlib.metadata as md
import os
import sys
from pathlib import Path

PACKAGES = {
    'nvidia-cuda-runtime-cu12': ('12.9.79', ('cudart64_12.dll',)),
    'nvidia-cublas-cu12': ('12.9.2.10', ('cublas64_12.dll', 'cublasLt64_12.dll')),
    'nvidia-cudnn-cu12': ('9.29.0.40', ('cudnn64_9.dll', 'cudnn_ops64_9.dll')),
}


def inventory():
    rows = []
    for name, (target, dlls) in PACKAGES.items():
        version = None
        found = {}
        try:
            dist = md.distribution(name)
            version = dist.version
            for f in dist.files or ():
                if Path(f).name.lower() in {d.lower() for d in dlls}:
                    path = Path(dist.locate_file(f))
                    if path.is_file() and path.stat().st_size:
                        found[Path(f).name.lower()] = str(path.resolve())
        except md.PackageNotFoundError:
            pass
        missing = [d for d in dlls if d.lower() not in found]
        rows.append(dict(name=name, version=version, target=target, missing=missing,
                         files=found, ok=bool(version and not missing)))
    return rows


def repair_commands(rows):
    """Only known package names and pinned versions, never caller-supplied commands."""
    commands = []
    for row in rows:
        name = row['name']
        if name not in PACKAGES or row['ok']:
            continue
        cmd = [sys.executable, '-u', '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input']
        if row['version']:
            # Repair incomplete wheel without reinstalling all its dependencies.
            cmd += ['--force-reinstall', '--no-deps']
        commands.append(cmd + [f'{name}=={PACKAGES[name][0]}'])
    return commands


def smoke(name):
    """Fresh process, explicit CUDA only, offline cache; never CPU fallback."""
    from app import transcriber as tr
    import numpy as np
    import time
    from app.dev_settings import check_vram, MODELS
    if name not in MODELS:
        raise ValueError('Unknown model')
    ok, reason = tr.cuda_status()
    if not ok:
        raise RuntimeError(reason)
    enough, reason = check_vram(name)
    print(reason, flush=True)
    if not enough:
        print("Estimated VRAM exceeds free memory; testing actual allocation", flush=True)
    local = tr.cached_model_path(name)
    from faster_whisper import WhisperModel
    print(f'Loading {name} on CUDA (offline)', flush=True)
    m = WhisperModel(local, device='cuda', compute_type='int8_float16', local_files_only=True)
    try:
        start = time.perf_counter()
        segments, _ = m.transcribe(np.zeros(160000, dtype=np.float32), language='en', vad_filter=False, beam_size=1)
        list(segments)
        print(f'CUDA inference successful in {time.perf_counter()-start:.2f}s (synthetic silence, not speech benchmark)', flush=True)
    finally:
        m.model.unload_model(to_cpu=False)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--smoke':
        raise SystemExit('Usage: python -m app.gpu_dependencies --smoke hinglish-apex')
    smoke(sys.argv[2])
