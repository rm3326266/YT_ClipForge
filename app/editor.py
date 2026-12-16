from __future__ import annotations

import subprocess
from app.process_utils import quiet_process_options
import threading, time, os, re
from functools import lru_cache
from app.hardware import encoder_order, codec_args, mark_failed, filter_threads
import tempfile
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from app.captions import generate_ass_subtitles
from app.config import EXPORTS_DIR, FILTER_PRESETS, get_ffmpeg_exe
from app.models import ClipCandidate, LayoutMode, RenderSettings

def probe_video_dimensions(video_path: Path) -> tuple[int, int, float]:
    """Return (width, height, fps) using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 1920, 1080, 30.0
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        return w, h, fps
    finally:
        cap.release()


@lru_cache(maxsize=128)
def _sample_faces(path, size, mtime, start, end, src_w, src_h, samples):
    """One input seek and sequential low-resolution decode, not dozens of random seeks."""
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml') if hasattr(cv2,'CascadeClassifier') else None
    if cascade is None or cascade.empty(): return ()
    width=320; height=max(2,round(width*src_h/src_w/2)*2)
    duration=end-start; rate=samples/max(duration,.1)
    cmd=[get_ffmpeg_exe(),'-nostdin','-v','error','-ss',str(start),'-i',path,'-t',str(duration),'-an','-vf',f'fps={rate:.8f},scale={width}:{height}:flags=fast_bilinear,format=gray','-frames:v',str(samples),'-threads','1','-f','rawvideo','pipe:1']
    try: r=subprocess.run(cmd,capture_output=True,timeout=max(25,min(120,duration*2)), **quiet_process_options())
    except (OSError,subprocess.TimeoutExpired): return ()
    if r.returncode: return ()
    frame_size=width*height; result=[]
    for i in range(len(r.stdout)//frame_size):
        image=np.frombuffer(r.stdout[i*frame_size:(i+1)*frame_size],dtype=np.uint8).reshape(height,width)
        faces=cascade.detectMultiScale(image,1.2,5,minSize=(22,22))
        center=None
        if len(faces):
            x,y,w,h=max(faces,key=lambda f:f[2]*f[3]); center=float(x+w/2)/width
        result.append((min(duration,(i+.5)/rate),center))
    return tuple(result)

def _face_samples(path,start,end,w,h,count):
    stat=path.stat()
    return _sample_faces(str(path.resolve()),stat.st_size,stat.st_mtime_ns,start,end,w,h,count)

def _face_summary(samples):
    centers=[x for _,x in samples if x is not None]
    return (float(np.median(centers)),len(centers)/len(samples)) if centers else (None,0.)

def _crop_from_samples(samples,width,height):
    crop_width=max(2,int(height*9/16)//2*2); last=width/2; positions=[]
    for t,x in samples:
        if x is not None: last=.55*last+.45*x*width
        positions.append((t,max(0,min(width-crop_width,last-crop_width/2))))
    if len(positions)<2 or not any(x is not None for _,x in samples): return None
    expr=f'{positions[-1][1]:.2f}'
    for (t0,x0),(t1,x1) in reversed(list(zip(positions,positions[1:]))):
        if t1>t0: expr=f'if(lt(t,{t1:.3f}),{x0:.2f}+({x1-x0:.2f})*clip((t-{t0:.3f})/{t1-t0:.3f},0,1),{expr})'
    return expr

def _ffmpeg_escape_filter_path(path: Path) -> str:
    s = path.resolve().as_posix()
    # Escape drive colon C:/ -> C\:/ and single quotes
    s = s.replace(":", "\\:").replace("'", "\\'")
    return s


def _build_filter_complex(
    src_w: int,
    src_h: int,
    layout: LayoutMode,
    face_x_norm: Optional[float],
    filter_preset: str,
    ass_path: Optional[Path],
    crop_expr: Optional[str] = None,
    subtle_zoom: bool = False,
    resolution: int = 1080,
    performance: str = "balanced",
) -> str:
    w=resolution; h=w*16//9; half=h//2
    scale_flags={"fast":"fast_bilinear","balanced":"bilinear","quality":"bicubic"}[performance]
    preset = FILTER_PRESETS.get(filter_preset, FILTER_PRESETS["clean_vibrant"])
    vf=preset.vf
    if performance=="fast": vf=",".join(x for x in vf.split(",") if not x.startswith("unsharp="))
    color_vf = f",{vf}" if vf else ""
    zoom = f",scale={int(w*1.04)//2*2}:{int(h*1.04)//2*2}:flags={scale_flags},crop={w}:{h}:x=(iw-ow)/2:y=(ih-oh)/2" if subtle_zoom else ""
    sub_vf = (
        f",subtitles='{ass_path.name}'"
        if ass_path is not None
        else ""
    )

    if layout == LayoutMode.smart_crop:
        # Crop a 9:16 window from the source frame centered around face_x_norm
        target_aspect = 9.0 / 16.0
        if src_w / max(src_h, 1) >= target_aspect:
            crop_h = src_h
            crop_w = int(round(src_h * target_aspect))
            crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
            cx = (face_x_norm if face_x_norm is not None else 0.5) * src_w
            crop_x = int(round(cx - crop_w / 2.0))
            crop_x = max(0, min(src_w - crop_w, crop_x))
            crop_y = 0
        else:
            crop_w = src_w
            crop_h = int(round(src_w / target_aspect))
            crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))
            crop_x = 0
            crop_y = max(0, (src_h - crop_h) // 2)

        return (
            f"[0:v]crop={crop_w}:{crop_h}:'{crop_expr or crop_x}':{crop_y},"
            f"scale={w}:{h}:flags={scale_flags},setsar=1{color_vf}{zoom}{sub_vf}[vout]"
        )

    if layout == LayoutMode.split_cam:
        # Top half: speaker/center crop (1080x960); Bottom half: wide/gameplay fit (1080x960)
        cx = (face_x_norm if face_x_norm is not None else 0.5) * src_w
        top_aspect = 1080.0 / 960.0
        top_h = src_h
        top_w = min(src_w, int(round(top_h * top_aspect)))
        top_w = max(2, top_w - (top_w % 2))
        top_x = max(0, min(src_w - top_w, int(round(cx - top_w / 2.0))))
        return (
            f"[0:v]split=2[vtop][vbot];"
            f"[vtop]crop={top_w}:{top_h}:{top_x}:0,scale={w}:{half}:flags={scale_flags}[top_s];"
            f"[vbot]scale={w}:{half}:force_original_aspect_ratio=increase:flags={scale_flags},crop={w}:{half}[bot_s];"
            f"[top_s][bot_s]vstack=inputs=2,setsar=1{color_vf}{zoom}{sub_vf}[vout]"
        )

    # Default: blur_bg (works universally for gaming, comedy, multi-person podcasts)
    return (
        f"[0:v]split=2[bg][fg];"
        f"[bg]scale={w//4//2*2}:{h//4}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
        f"crop={w//4//2*2}:{h//4},boxblur=6:2,eq=brightness=-0.06,scale={w}:{h}:flags=bilinear[bg_blur];"
        f"[fg]scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags={scale_flags}{color_vf}[fg_s];"
        f"[bg_blur][fg_s]overlay=(W-w)/2:(H-h)/2,setsar=1{zoom}{sub_vf}[vout]"
    )


def render_short_clip(
    source_video: Path,
    job_id: str,
    clip: ClipCandidate,
    settings: RenderSettings,
    progress_cb=lambda p: None,
    cancel_event=None,
    stage_cb=lambda stage, **kw: None,
) -> Path:
    """Render an accepted clip into a 720p or 1080p vertical MP4."""
    ffmpeg_exe = get_ffmpeg_exe()
    out_dir = EXPORTS_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip.id}_short.mp4"

    src_w, src_h, _ = probe_video_dimensions(source_video)
    clip_dur = max(1.0, clip.end - clip.start)
    if cancel_event and cancel_event.is_set(): raise RenderCancelled("Cancelled")

    stage_cb('Preparing framing')
    resolved_layout=settings.layout
    samples=()
    track=settings.face_tracking
    if resolved_layout!=LayoutMode.blur_bg and track!='off':
        samples=_face_samples(source_video,clip.start,clip.end,src_w,src_h, min(18,max(6,int(clip_dur/2))) if track=='dynamic' and settings.dynamic_crop else 6)
    face_x_norm,face_ratio=_face_summary(samples)
    if resolved_layout==LayoutMode.auto:
        resolved_layout=LayoutMode.smart_crop if face_ratio>=.42 else LayoutMode.blur_bg
    crop_expr=_crop_from_samples(samples,src_w,src_h) if resolved_layout==LayoutMode.smart_crop and track=='dynamic' and settings.dynamic_crop and src_w/src_h>=9/16 else None
    if cancel_event and cancel_event.is_set(): raise RenderCancelled('Cancelled')
    stage_cb('Preparing captions and filters')
    with tempfile.TemporaryDirectory(prefix="ytclip_render_") as tmp:
        ass_path: Optional[Path] = None
        caption_words=clip.words if clip.caption_overrides is None else clip.caption_overrides
        if settings.burn_captions and caption_words:
            ass_path = generate_ass_subtitles(
                out_ass_path=Path(tmp) / f"{clip.id}.ass",
                words=caption_words,
                clip_start=clip.start,
                clip_duration=clip_dur,
                style=settings.caption_style,
                manual=clip.caption_overrides is not None,
            )

        filter_complex = _build_filter_complex(
            src_w=src_w,
            src_h=src_h,
            layout=resolved_layout,
            face_x_norm=face_x_norm,
            filter_preset=settings.filter_preset,
            ass_path=ass_path,
            crop_expr=crop_expr,
            subtle_zoom=settings.subtle_zoom,
            resolution=settings.resolution, performance=settings.performance,
        )

        audio_filter = (
            "loudnorm=I=-14:TP=-1.5:LRA=11" if settings.normalize_audio else "anull"
        )

        # Trim only leading/trailing silence, keeping internal context and subtitle alignment.
        # Input is sliced again after detecting silence so timestamps stay absolute.
        actual_start, actual_end = clip.start, clip.end
        if settings.trim_silence:
            stage_cb("Trimming edge silence")
            actual_start, actual_end = _trim_edge_silence(source_video, clip.start, clip.end)
            if ass_path:
                generate_ass_subtitles(ass_path,caption_words,actual_start,actual_end-actual_start,settings.caption_style,manual=clip.caption_overrides is not None)
            if actual_start != clip.start and crop_expr:
                filter_complex = _build_filter_complex(src_w,src_h,resolved_layout,face_x_norm,settings.filter_preset,ass_path,None,settings.subtle_zoom,settings.resolution,settings.performance)
        render_duration=actual_end-actual_start
        caption_events=[]
        if ass_path:
            for line in ass_path.read_text(encoding='utf-8').splitlines():
                if line.startswith('Dialogue: '):
                    fields=line.split(',',9)
                    caption_events.append({'start':fields[1],'end':fields[2],'ass_text':fields[9]})
        partial=out_path.with_suffix('.partial.mp4')
        def _run_encode(encoder):
            stage_cb('Encoding',encoder=encoder,speed=0.,eta=None)
            v_codec_args=codec_args(encoder,settings.performance)
            from app.dev_settings import settings as developer_settings
            cmd = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y", "-nostdin", "-filter_complex_threads", str(filter_threads()),
                "-progress", "pipe:1", "-nostats",
                "-ss",
                f"{actual_start:.3f}",
                "-t",
                f"{render_duration:.3f}",
                "-threads", str(developer_settings().cpu_threads),
                "-i",
                str(source_video.resolve()),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "0:a?",
                "-af",
                audio_filter,
                *v_codec_args,
                *( ["-threads",str(developer_settings().cpu_threads)] if encoder=="libx264" else [] ),
                "-r",
                str(settings.fps),
                "-pix_fmt",
                "nv12" if encoder=="h264_qsv" else "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k", "-ar", "48000",
                "-movflags",
                "+faststart",
                str(partial.resolve()),
            ]
            return _run_progress(cmd, render_duration, progress_cb, cancel_event, tmp, stage_cb, encoder)

        try:
            stage_cb('Selecting encoder')
            encoders=encoder_order(ffmpeg_exe,settings.encoder,settings.use_nvenc)
            preferred={'nvidia':'h264_nvenc','intel':'h264_qsv'}.get(settings.encoder)
            if preferred and preferred!=encoders[0]: stage_cb('Encoder unavailable',warning=f'{preferred} unavailable; using {encoders[0]}')
            for encoder in encoders:
                if cancel_event and cancel_event.is_set(): raise RenderCancelled('Cancelled')
                res=_run_encode(encoder)
                if res.returncode==0: break
                mark_failed(encoder)
                partial.unlink(missing_ok=True)
                if encoder!=encoders[-1]: stage_cb('Encoder fallback',warning=f'{encoder} failed; trying next encoder')
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg render failed: {res.stderr.strip()}")
            os.replace(partial,out_path)
            # These are the exact source seek and duration arguments sent to FFmpeg.
            clip.render_details={'start':float(f'{actual_start:.3f}'),
                                 'duration':float(f'{render_duration:.3f}'),
                                 'caption_mode':('manual' if clip.caption_overrides is not None else 'automatic') if settings.burn_captions else 'disabled',
                                 'caption_style':settings.caption_style,
                                 'caption_events':caption_events}
            progress_cb(100)
        finally:
            partial.unlink(missing_ok=True)
    return out_path


class RenderCancelled(RuntimeError): pass


def _run_progress(cmd, duration, callback, cancel_event, cwd=None, stage_cb=lambda stage,**kw: None, encoder=""):
    import tempfile
    from queue import Queue, Empty
    with tempfile.TemporaryFile() as err:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1,cwd=cwd,**quiet_process_options())
        q=Queue()
        def reader():
            for line in proc.stdout: q.put(line)
            q.put(None)
        threading.Thread(target=reader,daemon=True).start()
        deadline=time.monotonic()+max(180, duration*30)
        last=-1; speed=0.; last_report=0.; p=0
        try:
            while True:
                if cancel_event and cancel_event.is_set(): raise RenderCancelled('Render cancelled')
                if time.monotonic()>deadline: raise TimeoutError('FFmpeg render timed out')
                try: line=q.get(timeout=.2)
                except Empty: continue
                if line is None: break
                if line.startswith('speed='):
                    try: speed=float(line.split('=')[1].strip().rstrip('x'))
                    except ValueError: pass
                if line.startswith('progress=') and time.monotonic()-last_report>=1:
                    stage_cb('Encoding',encoder=encoder,speed=speed,eta=duration*(1-p/100)/speed if speed>0 else None); last_report=time.monotonic()
                if line.startswith('out_time_us='):
                    try: p=min(99,max(0,int(float(line.split('=')[1])/1e6/duration*100)))
                    except ValueError: continue
                    if p>last: callback(p); last=p
            code=proc.wait(timeout=10); err.seek(0)
            return subprocess.CompletedProcess(cmd,code,'',err.read().decode(errors='replace')[-4000:])
        finally:
            if proc.poll() is None: proc.kill(); proc.wait()
            proc.stdout.close()


def _trim_edge_silence(path,start,end):
    cmd=[get_ffmpeg_exe(),'-nostdin','-hide_banner','-ss',str(start),'-t',str(end-start),'-i',str(path),'-vn','-af','silencedetect=noise=-35dB:d=0.5','-f','null','-']
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=120,**quiet_process_options())
    dur=end-start; left=0.; right=dur; pending=None
    for line in r.stderr.splitlines():
        m=re.search(r'silence_start: ([\d.]+)',line)
        if m: pending=float(m.group(1))
        m=re.search(r'silence_end: ([\d.]+)',line)
        if m and pending is not None:
            stop=float(m.group(1))
            if pending<.1: left=max(0,stop-.12)
            if stop>=dur-.15: right=min(dur,pending+.12)
            pending=None
    if pending is not None: right=min(dur,pending+.12)
    return (start+left,start+right) if right-left>=1 else (start,end)


