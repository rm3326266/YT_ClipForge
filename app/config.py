from __future__ import annotations

import shutil
import subprocess
from app.process_utils import quiet_process_options
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
PREVIEWS_DIR = DATA_DIR / "previews"
EXPORTS_DIR = BASE_DIR / "exports"
JOBS_DIR = DATA_DIR / "jobs"

for _d in (DATA_DIR, DOWNLOADS_DIR, PREVIEWS_DIR, EXPORTS_DIR, JOBS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_exe() -> str:
    """Resolve system ffmpeg or fall back to imageio-ffmpeg bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def has_nvenc(ffmpeg_exe: str | None = None) -> bool:
    """Return True only if the NVENC smoke test succeeds."""
    from app.hardware import available_encoders
    return available_encoders(ffmpeg_exe).get('h264_nvenc',{}).get('ok',False)


def has_nvidia_gpu() -> bool:
    """Return True if nvidia-smi reports an NVIDIA GPU."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            **quiet_process_options(),
            text=True,
            timeout=5,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


@dataclass(frozen=True)
class FilterPreset:
    key: str
    label: str
    description: str
    vf: str


FILTER_PRESETS: dict[str, FilterPreset] = {
    "clean_vibrant": FilterPreset(
        key="clean_vibrant",
        label="Clean Vibrant",
        description="Balanced contrast, subtle saturation boost, crisp detail",
        vf="eq=contrast=1.07:brightness=0.01:saturation=1.18,unsharp=5:5:0.75:5:5:0.0",
    ),
    "podcast_crisp": FilterPreset(
        key="podcast_crisp",
        label="Podcast Crisp",
        description="Bright clean midtones, natural skin tones, sharp speech clarity",
        vf="eq=contrast=1.05:brightness=0.03:saturation=1.10:gamma=1.03,unsharp=5:5:0.85:5:5:0.0",
    ),
    "cinematic": FilterPreset(
        key="cinematic",
        label="Cinematic Punch",
        description="Rich shadows, punchy contrast, subtle warm film look",
        vf="eq=contrast=1.14:brightness=-0.01:saturation=1.12,colorbalance=rs=0.03:gs=0.0:bs=-0.03,unsharp=5:5:0.65:5:5:0.0",
    ),
    "gaming_neon": FilterPreset(
        key="gaming_neon",
        label="Gaming Neon",
        description="High vibrancy and crisp edges for streams and gameplay",
        vf="eq=contrast=1.10:brightness=0.01:saturation=1.32,unsharp=5:5:1.0:5:5:0.0",
    ),
    "none": FilterPreset(
        key="none",
        label="Raw (No Color Filter)",
        description="Keep original colors without grading",
        vf="",
    ),
}


CONTENT_PROFILES: dict[str, dict] = {
    "auto": {
        "label": "Auto Detect",
        "min_dur": 20.0,
        "max_dur": 56.0,
        "target_dur": 38.0,
        "heatmap_weight": 0.55,
        "energy_weight": 0.30,
        "hook_weight": 0.15,
        "default_layout": "auto",
        "default_filter": "clean_vibrant",
    },
    "podcast": {
        "label": "Podcast / Interview",
        "min_dur": 22.0,
        "max_dur": 58.0,
        "target_dur": 42.0,
        "heatmap_weight": 0.55,
        "energy_weight": 0.20,
        "hook_weight": 0.25,
        "default_layout": "smart_crop",
        "default_filter": "podcast_crisp",
    },
    "comedy": {
        "label": "Comedy / Standup / Show",
        "min_dur": 18.0,
        "max_dur": 55.0,
        "target_dur": 35.0,
        "heatmap_weight": 0.45,
        "energy_weight": 0.40,
        "hook_weight": 0.15,
        "default_layout": "auto",
        "default_filter": "cinematic",
    },
    "gaming": {
        "label": "Gaming / Stream",
        "min_dur": 15.0,
        "max_dur": 50.0,
        "target_dur": 30.0,
        "heatmap_weight": 0.45,
        "energy_weight": 0.45,
        "hook_weight": 0.10,
        "default_layout": "blur_bg",
        "default_filter": "gaming_neon",
    },
}
