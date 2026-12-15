from __future__ import annotations

import json
import re
import math
from pathlib import Path
from typing import Callable, Optional

from app.config import DOWNLOADS_DIR, get_ffmpeg_exe


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    return cleaned[:80] or "video"


def parse_youtube_heatmap(info: dict, duration: float) -> list[tuple[float, float, float]]:
    """Return list of (start_time, end_time, value) normalized to [0.0, 1.0]."""
    raw = info.get("heatmap") or []
    points: list[tuple[float, float, float]] = []
    for item in raw:
        try:
            s = float(item.get("start_time", 0.0))
            e = float(item.get("end_time", s))
            v = float(item.get("value", 0.0))
            if e > s:
                points.append((s, e, max(0.0, min(1.0, v))))
        except (TypeError, ValueError):
            continue
    if not points and duration > 0:
        return []
    return points


def _parse_json3_subtitles(sub_path: Path) -> list[dict]:
    """Parse YouTube json3 captions into [{start, end, text, words}, ...] with word timings."""
    if not sub_path.exists():
        return []
    try:
        data = json.loads(sub_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return []

    segments: list[dict] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        start_ms = ev.get("tStartMs")
        dur_ms = ev.get("dDurationMs", 2500)
        if start_ms is None:
            continue

        ev_start = start_ms / 1000.0
        ev_end = (start_ms + dur_ms) / 1000.0
        raw_words: list[dict] = []
        tokens: list[str] = []

        for idx, s in enumerate(segs):
            txt = (s.get("utf8") or "").replace("\n", " ").strip()
            if not txt:
                continue
            offset_ms = s.get("tOffsetMs", 0)
            w_start = (start_ms + offset_ms) / 1000.0
            # Estimate word end from next segment offset or event end
            next_offset = None
            for nxt in segs[idx + 1 :]:
                if (nxt.get("utf8") or "").strip():
                    next_offset = nxt.get("tOffsetMs")
                    break
            w_end = (
                (start_ms + next_offset) / 1000.0
                if next_offset is not None
                else ev_end
            )
            w_end = max(w_start + 0.08, min(ev_end, w_end))
            for part in txt.split():
                tokens.append(part)
                raw_words.append(
                    {"word": part, "start": round(w_start, 3), "end": round(w_end, 3)}
                )

        text = re.sub(r"\s+", " ", " ".join(tokens)).strip()
        if not text:
            continue
        segments.append(
            {"start": ev_start, "end": ev_end, "text": text, "words": raw_words}
        )
    return segments


def source_format(height: int) -> str:
    """Cap source resolution; do not silently download a larger source."""
    if height not in (480, 720, 1080):
        raise ValueError("Unsupported source resolution")
    return (f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={height}][ext=mp4]/"
            f"bestvideo[height<={height}]+bestaudio/best[height<={height}]")


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


class DownloadTelemetry:
    """Track individual audio/video files without treating one as the entire job."""
    def __init__(self):
        self.files = {}

    def update(self, event):
        status = event.get('status')
        if status not in ('downloading', 'finished'):
            return None
        key = str(event.get('filename') or event.get('tmpfilename') or 'media')
        previous = self.files.get(key, {})
        downloaded = _number(event.get('downloaded_bytes'))
        exact = _number(event.get('total_bytes')) or None
        estimate = _number(event.get('total_bytes_estimate')) or None
        total = exact or estimate or previous.get('total')
        estimated = not bool(exact) and (bool(estimate) or previous.get('estimated', False))
        if downloaded is None:
            downloaded = total if status == 'finished' and total is not None else previous.get('downloaded', 0)
        if status == 'finished':
            total = downloaded if downloaded > 0 else total
            estimated = False if downloaded > 0 else estimated
        if total is not None and downloaded > total:
            total = downloaded
            estimated = True
        entry = dict(downloaded=downloaded, total=total, estimated=estimated)
        self.files[key] = entry
        info = event.get('info_dict') or {}
        kind = 'Audio' if info.get('vcodec') == 'none' else 'Video + audio' if info.get('acodec') not in (None, 'none') else 'Video / media'
        return dict(phase='stream_complete' if status == 'finished' else 'downloading',
                    file_label=kind, downloaded_bytes=int(downloaded), total_bytes=int(total) if total else None,
                    estimated=bool(estimated), percent=round(min(100, downloaded/total*100),1) if total else None,
                    speed_bps=_number(event.get('speed')) if status == 'downloading' else None,
                    eta_seconds=_number(event.get('eta')) if status == 'downloading' else None,
                    session_bytes=int(sum(f['downloaded'] for f in self.files.values())))


def download_youtube_video(
    url: str,
    job_id: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    source_resolution: int = 720,
    transfer_cb: Optional[Callable[[dict], None]] = None,
    *, include_heatmap: bool = True,
) -> dict:
    """Import authorized video media and metadata without requesting remote captions.

    The analysis worker generates captions locally with Whisper when enabled.
    Existing cached JSON3 captions, if present, can still be read.
    """
    import yt_dlp
    job_dir = DOWNLOADS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()

    telemetry = DownloadTelemetry()
    last = {}

    def _hook(d: dict) -> None:
        nonlocal last
        metrics = telemetry.update(d)
        if metrics is None:
            return
        last = metrics
        if progress_cb:
            progress_cb(min(44, 5 + int((metrics['percent'] or 0) * .39)),
                        'Downloading source media...' if d.get('status') == 'downloading' else 'Media stream received...')
        if transfer_cb:
            transfer_cb(metrics)

    def _post_hook(d: dict) -> None:
        if d.get('status') == 'started':
            if transfer_cb:
                transfer_cb({**last, 'phase': 'merging', 'speed_bps': None, 'eta_seconds': None})
            if progress_cb:
                progress_cb(48, 'Merging / processing downloaded media...')

    ydl_opts = {
        "format": source_format(source_resolution),
        "merge_output_format": "mp4",
        "outtmpl": str(job_dir / "%(id)s.%(ext)s"),
        "ffmpeg_location": str(Path(ffmpeg_exe).resolve()),
        # Remote captions are not required: Whisper generates them locally.
        "writesubtitles": False,
        "writeautomaticsub": False,
        "color": "never",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 25,
        "retries": 3,
        "match_filter": yt_dlp.utils.match_filter_func("duration <= 14400 & !is_live"),
        "progress_hooks": [_hook],
        "postprocessor_hooks": [_post_hook],
        "continuedl": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            prepared = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as exc:
        message = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(exc))
        if "429" in message:
            raise RuntimeError(
                "YouTube rate-limited the media request (HTTP 429). "
                "Stop retrying for now, or use Import File with an authorized local video."
            ) from exc
        if "403" in message:
            raise RuntimeError("YouTube refused the media request (HTTP 403). Import an authorized local source file if the issue persists.") from exc
        raise RuntimeError(message) from exc

    video_id = info.get("id") or job_id
    video_path = prepared.with_suffix(".mp4")
    if not video_path.exists():
        mp4_files = list(job_dir.glob("*.mp4"))
        if mp4_files:
            video_path = mp4_files[0]
        else:
            media_files = [
                p for p in job_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
            ]
            if not media_files:
                raise RuntimeError("Download completed but no video file was produced.")
            video_path = media_files[0]

    if transfer_cb:
        transfer_cb({**last, "phase": "complete", "speed_bps": None, "eta_seconds": None, "output_bytes": video_path.stat().st_size})
    duration = float(info.get("duration") or 0.0)
    heatmap = parse_youtube_heatmap(info, duration) if include_heatmap else []

    # Load any downloaded json3 subtitle file
    caption_segments: list[dict] = []
    for sub_file in sorted(job_dir.glob("*.json3")):
        caption_segments = _parse_json3_subtitles(sub_file)
        if caption_segments:
            break

    return {
        "video_id": video_id,
        "title": info.get("title") or "Untitled Video",
        "channel": info.get("channel") or info.get("uploader") or "",
        "duration": duration,
        "thumbnail": info.get("thumbnail") or "",
        "video_path": video_path,
        "heatmap": heatmap,
        "captions": caption_segments,
    }


def local_video_info(path: Path, title: str) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, _ = cap.read()
        if not ok or fps <= 0 or count <= 0:
            raise ValueError('Cannot decode this video. Try an MP4 with H.264 video.')
        duration = count / fps
        if not 2 <= duration <= 14400:
            raise ValueError('Source must be between 2 seconds and 4 hours.')
    finally:
        cap.release()
    return dict(video_id=path.stem, title=title, channel='Local source', duration=duration,
                thumbnail='', video_path=path, heatmap=[], captions=[])
