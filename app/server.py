from __future__ import annotations
import os, re, uuid, json, shutil
from pathlib import Path
from urllib.parse import urlparse
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form, Query
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from app.config import CONTENT_PROFILES, EXPORTS_DIR, DOWNLOADS_DIR, FILTER_PRESETS, get_ffmpeg_exe, has_nvidia_gpu, has_nvenc
from app.job_manager import batch_update_status, create_analysis_job, get_job, load_all_jobs, start_render_job, update_clip, cancel_job, create_bundle, JobConflict, _JOBS_LOCK, _save_job, _editable, write_metadata, store, skip_speaker, start_speaker, retry_ai_analysis, refresh_diagnostic, fresh_analysis, delete_project, source_metadata
from app.models import AnalyzeRequest, BatchStatusRequest, ClipUpdateRequest, RenderRequest
from app import advanced_models as am, first_launch as fl
from app.transcriber import is_whisper_available
from app.hardware import available_encoders
from pydantic import BaseModel, Field
STATIC_DIR=Path(__file__).resolve().parent/'static'
app=FastAPI(title='YT ClipForge',version='4.4.0')
app.mount('/static',StaticFiles(directory=str(STATIC_DIR)),name='static')

@app.middleware('http')
async def local_only(request:Request,call_next):
    # Reject DNS rebinding and browser cross-origin requests. Desktop server binds loopback.
    host=request.url.hostname
    if host not in {'127.0.0.1','localhost','::1','testserver'}:
        return JSONResponse({'detail':'Local access only'},403)
    origin=request.headers.get('origin')
    if origin and origin != str(request.base_url).rstrip('/'):
        return JSONResponse({'detail':'Cross-origin requests not allowed'},403)
    if request.method not in {'GET','HEAD','OPTIONS'} and request.headers.get('sec-fetch-site')=='cross-site':
        return JSONResponse({'detail':'Cross-site requests not allowed'},403)
    return await call_next(request)

@app.exception_handler(ValueError)
async def invalid(request,exc): return JSONResponse({'detail':str(exc)},409 if isinstance(exc,JobConflict) else 400)

def _required(jid):
    j=get_job(jid)
    if not j: raise HTTPException(404,'Job not found')
    return j

def _clip(jid,cid):
    j=_required(jid); c=next((c for c in j.clips if c.id==cid),None)
    if not c: raise HTTPException(404,'Clip not found')
    return j,c

def _stream_file_range(path:Path,request:Request,media_type='video/mp4'):
    if not path.is_file(): raise HTTPException(404,'File not found')
    size=path.stat().st_size; start,end=0,size-1; status=200
    value=request.headers.get('range')
    if value:
        match=re.fullmatch(r'bytes=(\d*)-(\d*)',value)
        if not match or not any(match.groups()): raise HTTPException(416,'Invalid range',headers={'Content-Range':f'bytes */{size}'})
        a,b=match.groups()
        if not a: start=max(0,size-int(b))
        else: start=int(a); end=min(end,int(b)) if b else end
        if start>end or start>=size: raise HTTPException(416,'Invalid range',headers={'Content-Range':f'bytes */{size}'})
        status=206
    def chunks():
        with path.open('rb') as f:
            f.seek(start); left=end-start+1
            while left:
                block=f.read(min(left,512*1024))
                if not block:break
                left-=len(block); yield block
    headers={'Accept-Ranges':'bytes','Content-Length':str(end-start+1)}
    if status==206:headers['Content-Range']=f'bytes {start}-{end}/{size}'
    return StreamingResponse(chunks(),status_code=status,media_type=media_type,headers=headers)

@app.get('/',response_class=HTMLResponse)
def index():
    fl.maybe_start()
    page='index.html' if fl.ready() else 'setup.html'
    return HTMLResponse((STATIC_DIR/page).read_text(encoding='utf-8'),headers={'Cache-Control':'no-store'})

@app.get('/api/first-launch')
def first_launch_status():
    fl.maybe_start()
    return fl.state()

class FirstLaunchRequest(BaseModel):
    token: str = Field(default='',max_length=256,repr=False)
    component: str | None = None

@app.post('/api/first-launch/install')
def first_launch_install(req:FirstLaunchRequest):
    with _JOBS_LOCK:
        ensure_idle()
        return fl.start(install=True,token=req.token,component=req.component)

@app.post('/api/first-launch/check')
def first_launch_check(req:FirstLaunchRequest=FirstLaunchRequest()):
    with _JOBS_LOCK:
        ensure_idle()
        return fl.start(token=req.token)


@app.post('/api/first-launch/cancel')
def first_launch_cancel():
    if mm.task().get('action')!='setup':raise ValueError('No setup download is active.')
    return mm.cancel()


def _turbo_present():
    try:tr.cached_model_path('large-v3-turbo');return True
    except Exception:return False

def _apex_present():
    try:tr.cached_model_path('hinglish-apex');return True
    except Exception:return False

@app.get('/api/health')
async def health():
    # Uvicorn only serves requests once application startup has completed.
    # Keep this independent of hardware, model, filesystem and network probes.
    return {'service':'yt-clipforge','status':'ready','version':app.version}

@app.get('/api/system')
def system_info():
    try: exe=get_ffmpeg_exe(); ok=True
    except Exception: exe=''; ok=False
    encoders=available_encoders(exe) if ok else {}
    return dict(hinglish_apex_installed=_apex_present(),turbo_installed=_turbo_present(),encoders=encoders,has_gpu=has_nvidia_gpu(),has_nvenc=encoders.get('h264_nvenc',{}).get('ok',False),ffmpeg_ok=ok,whisper_available=is_whisper_available(),semantic_model=am.ollama_model(),diarization_configured=bool(am.speaker_path()),presets=[dict(key=p.key,label=p.label,description=p.description) for p in FILTER_PRESETS.values()],content_profiles=CONTENT_PROFILES)

@app.get('/api/jobs')
def list_jobs(): return [j.model_dump() for j in load_all_jobs()[:15]]

# Project and video library API; existing job endpoints remain compatible.
@app.get('/api/projects')
def list_projects():
    with _JOBS_LOCK:
        load_all_jobs()
        return store().projects()

class ProjectRename(BaseModel):
    name: str = Field(min_length=1,max_length=120)

@app.patch('/api/projects/{job_id}')
def rename_project(job_id:str, req:ProjectRename):
    with _JOBS_LOCK:
        _editable(_required(job_id))
        name=req.name.strip()
        if not name: raise ValueError('Project name cannot be empty')
        store().rename(job_id,name)
        return {'job_id':job_id,'name':name}

@app.delete('/api/projects/{job_id}')
def remove_project(job_id:str):
    _required(job_id)
    return delete_project(job_id)

@app.get('/api/library')
def video_library():
    with _JOBS_LOCK:
        load_all_jobs()
        return store().videos()

@app.post('/api/library/{video_id}/analyze')
def analyze_library_video(video_id:int,req:AnalyzeRequest):
    if not req.authorized: raise ValueError('Confirm source rights before reusing a video.')
    with _JOBS_LOCK:
        load_all_jobs(); video=store().video(video_id)
        if video is None or not Path(video['path']).is_file():
            raise HTTPException(404,'Library media is missing. Import the original video again.')
        preflight_model(req)
        # Reanalysis reads the cached source without copying or downloading it.
        req=req.model_copy(update={'url':'','fresh_transcription':req.pipeline=='ai_first'})
        if req.pipeline=='ai_first':
            from app.source_cache import youtube_id
            info=source_metadata(video,youtube_id(video['source_url']))
            return create_analysis_job(req,Path(video['path']),video['title'],info).model_dump()
        return create_analysis_job(req,Path(video['path']),video['title']).model_dump()

@app.post('/api/jobs/analyze')
def analyze_url(req:AnalyzeRequest):
    parsed=urlparse(req.url)
    if parsed.scheme!='https' or parsed.hostname not in {'youtube.com','www.youtube.com','m.youtube.com','youtu.be'} or parsed.username or parsed.password: raise ValueError('Use a valid HTTPS YouTube video URL.')
    preflight_model(req)
    return create_analysis_job(req).model_dump()

@app.post('/api/jobs/import')
def import_video(file:UploadFile=File(...),settings:str=Form(...)):
    req=AnalyzeRequest.model_validate_json(settings)
    if not req.authorized: raise ValueError('Confirm source rights before importing.')
    preflight_model(req)
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in {'.mp4','.mov','.mkv','.webm','.avi','.m4v'}:raise ValueError('Unsupported video format')
    folder=DOWNLOADS_DIR/('local_'+uuid.uuid4().hex); folder.mkdir(parents=True)
    path=folder/('source'+suffix); total=0
    try:
        with path.open('wb') as f:
            while block:=file.file.read(1024*1024):
                total+=len(block)
                if total>8*1024**3: raise ValueError('Maximum upload size is 8 GiB.')
                f.write(block)
        if not total: raise ValueError('Empty video file')
        return create_analysis_job(req,path,Path(file.filename or 'Local video').stem).model_dump()
    except Exception:
        shutil.rmtree(folder,ignore_errors=True);raise
    finally: file.file.close()

@app.get('/api/jobs/{job_id}')
def read_job(job_id:str):return _required(job_id).model_dump()
@app.post('/api/jobs/{job_id}/fresh-analysis')
def fresh_project(job_id:str,req:AnalyzeRequest):
    _required(job_id)
    if not req.authorized: raise ValueError("Confirm source rights before reusing a video.")
    req=AnalyzeRequest.model_validate({**req.model_dump(),"pipeline":"ai_first","fresh_transcription":True})
    preflight_model(req)
    return fresh_analysis(job_id,req).model_dump()

@app.post('/api/jobs/{job_id}/retry-ai')
def retry_ai(job_id:str,req:AnalyzeRequest):
    return retry_ai_analysis(job_id,req).model_dump()

@app.post('/api/jobs/{job_id}/diagnostic-report')
def generate_diagnostic(job_id:str):
    return refresh_diagnostic(job_id).model_dump()

@app.get('/api/jobs/{job_id}/clips/{clip_id}/captions')
def read_caption_draft(job_id:str,clip_id:str):
    from app.captions import caption_draft
    _,clip=_clip(job_id,clip_id)
    return [cue.model_dump() for cue in caption_draft(clip)]

@app.patch('/api/jobs/{job_id}/clips/{clip_id}')
def patch_clip(job_id:str,clip_id:str,patch:ClipUpdateRequest):
    c=update_clip(job_id,clip_id,patch)
    if not c:raise HTTPException(404,'Clip not found')
    return c.model_dump()
@app.post('/api/jobs/{job_id}/clips/batch-status')
def batch_status(job_id:str,req:BatchStatusRequest):
    _required(job_id);return batch_update_status(job_id,req.clip_ids,req.status).model_dump()
@app.post('/api/jobs/{job_id}/render')
def render_job(job_id:str,req:RenderRequest):
    j=start_render_job(job_id,req)
    if not j:raise HTTPException(404,'Source not available')
    return j.model_dump()
class SpeakerRequest(BaseModel):
    num_speakers: int | None = Field(default=None,ge=1,le=20)

@app.post('/api/jobs/{job_id}/speakers')
def speakers(job_id:str,req:SpeakerRequest):
    _required(job_id); return start_speaker(job_id,req.num_speakers).model_dump()

@app.post('/api/jobs/{job_id}/speakers/skip')
def speakers_skip(job_id:str):
    _required(job_id); return skip_speaker(job_id).model_dump()

@app.post('/api/jobs/{job_id}/cancel')
def cancel(job_id:str):
    _required(job_id);return cancel_job(job_id).model_dump()
@app.get('/api/jobs/{job_id}/video')
def stream_source_video(job_id:str,request:Request):
    j=_required(job_id)
    if not j.video_path:raise HTTPException(404,'Video not found')
    path=Path(j.video_path); mime={'.webm':'video/webm','.mov':'video/quicktime','.mkv':'video/x-matroska'}.get(path.suffix.lower(),'video/mp4')
    return _stream_file_range(path,request,mime)
@app.get('/api/jobs/{job_id}/exports/{clip_id}')
def stream_exported_short(job_id:str,clip_id:str,request:Request):
    j,c=_clip(job_id,clip_id)
    if c.render_status!='done' or not c.export_path:raise HTTPException(404,'Render not available')
    return _stream_file_range(Path(c.export_path),request)
@app.get('/api/jobs/{job_id}/download/{clip_id}')
def download(job_id:str,clip_id:str):
    j,c=_clip(job_id,clip_id)
    if c.render_status!='done' or not c.export_path or not Path(c.export_path).is_file():raise HTTPException(404,'Render not available')
    return FileResponse(c.export_path,filename=Path(c.export_path).name,media_type='video/mp4')
@app.get('/api/jobs/{job_id}/diagnostic-report')
def diagnostic_report(job_id:str):
    from app.diagnostic_report import REPORT_NAME
    with _JOBS_LOCK:
        job=_required(job_id); _editable(job)
        path=EXPORTS_DIR/job_id/REPORT_NAME
        if not job.report_ready or not path.is_file(): raise HTTPException(404,'Diagnostic report not available')
        return FileResponse(path,filename=REPORT_NAME,media_type='text/plain; charset=utf-8')

@app.get('/api/jobs/{job_id}/bundle')
def bundle(job_id:str):
    _required(job_id);path=create_bundle(job_id)
    return FileResponse(path,filename='clipforge_shorts.zip',media_type='application/zip')
@app.post('/api/jobs/{job_id}/open-exports')
def open_exports_folder(job_id:str):
    _required(job_id); folder=EXPORTS_DIR/job_id;folder.mkdir(parents=True,exist_ok=True)
    if hasattr(os,'startfile'):os.startfile(str(folder))
    return {'opened':str(folder)}
class Metrics(BaseModel):
    views:int=Field(ge=0);likes:int=Field(ge=0);comments:int=Field(ge=0)
@app.post('/api/jobs/{job_id}/clips/{clip_id}/metrics')
def metrics(job_id:str,clip_id:str,req:Metrics):
    with _JOBS_LOCK:
        j,c=_clip(job_id,clip_id);_editable(j);c.metrics=req.model_dump();_save_job(j);write_metadata(j)
    return c.model_dump()

# Developer tools are local-only, and resource changes cannot race active jobs.
from app import model_manager as mm
from app import dev_settings as ds
from app import transcriber as tr
from app import gpu_dependencies as gd
from app.job_manager import ensure_idle
from typing import Literal

@app.get('/api/developer')
def developer_info():
    return dict(settings=ds.settings().model_dump(),cores=ds.CORES,ram=ds.memory_info(),gpu=ds.gpu_info(),encoders=available_encoders(),gpu_packages=gd.inventory(),gpu_repair_supported=os.name=='nt',**mm.status())

@app.get('/api/resources')
def resources(): return dict(ram=ds.memory_info(),gpu=ds.gpu_info())

@app.get('/api/developer/models')
def developer_models(): return mm.inventory()

@app.get('/api/developer/ai-config')
def ai_config(): return dict(semantic_model=am.ollama_model(),diarization_configured=bool(am.speaker_path()))

@app.get('/api/developer/status')
def developer_status(): return dict(settings=ds.settings().model_dump(),cores=ds.CORES,**mm.status())

@app.get('/api/developer/logs')
def developer_logs(after:int=0): return ds.logs(after)

@app.put('/api/developer/settings')
def developer_settings(req:ds.DeveloperSettings):
    with _JOBS_LOCK:
        ensure_idle()
        if req.worker_roles()!=ds.settings().worker_roles() and not set(req.worker_roles().values())<=am.installed_ollama():raise ValueError('Install the selected worker models before assigning them.')
        mm.release_all(); tr._CUDA_WORKS=None; ds.save_settings(req)
    return req.model_dump()

class ModelAction(BaseModel):
    action: Literal['download','refresh','repair','install','preload','unload','release','probe','repair_gpu','cuda_test','speaker_cuda_install','speaker_cuda_repair','speaker_cuda_test','verify']
    model: Literal['large-v3-turbo','hinglish-apex','qwen3.5:0.8b','qwen3:1.7b','qwen3:4b-instruct-2507-q4_K_M','qwen3.5:4b','community-1']
    token: str = Field(default='',max_length=256,repr=False)

@app.post('/api/developer/action')
def developer_action(req:ModelAction):
    if req.action=='download' and req.model not in ('large-v3-turbo','community-1','qwen3.5:4b'):
        raise ValueError('Required models are managed by first-launch setup. Use Verify & repair for an installed model.')
    with _JOBS_LOCK:
        ensure_idle(); return mm.start(req.action,req.model,req.token)

@app.get('/api/developer/dependencies')
def dependency_inventory():
    from app import dependency_manager as dm
    return dict(packages=dm.inventory(),hints=dm.hints(ds.logs()),restart_required=dm.restart_required())

class DependencyRequest(BaseModel):
    action: Literal['check','repair']
    package: str = Field(default='',max_length=80)
    force: bool = False
    confirmed: bool = False

@app.post('/api/developer/dependencies')
def dependency_action(req:DependencyRequest):
    if req.action=='repair' and not req.confirmed:raise ValueError('Confirm package replacement before repair.')
    with _JOBS_LOCK:
        ensure_idle()
        return mm.start_dependency(req.action,req.package,req.force)

@app.post('/api/developer/cancel')
def developer_cancel(): return mm.cancel()

@app.on_event('startup')
def developer_startup():
    ds.install_library_logs()
    load_all_jobs()
    ds.log('System','ClipForge 4.4.0 started')
    # Preloading is deferred until the required-model check completes.


def preflight_model(req):
    if not req.authorized or not req.use_whisper: return
    if req.pipeline=='ai_first' and not am.ollama_model(): raise ValueError('Qwen is not configured. Restart ClipForge to run required-model setup.')
    try: tr.cached_model_path(req.whisper_model)
    except Exception as exc:
        ds.log('Faster-Whisper',f'Model cache unavailable: {req.whisper_model}','WARNING')
        raise ValueError(f'Faster-Whisper {req.whisper_model} is not installed. Open Developer → Model Manager to download it.' + (' Full transcription is required.' if req.pipeline=='ai_first' else ' Or disable transcription.')) from exc
