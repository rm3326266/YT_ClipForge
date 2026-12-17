from __future__ import annotations
import json, os, re, threading, uuid, zipfile, time
from pathlib import Path
from app.audio_energy import compute_audio_energy_curve
from app.config import EXPORTS_DIR, JOBS_DIR
from app.editor import render_short_clip, RenderCancelled
from app.extractor import download_youtube_video, local_video_info
from app.models import AnalyzeRequest, ClipStatus, ClipUpdateRequest, RenderRequest, RenderSettings, VideoJob
from app.scorer import generate_candidate_clips, refine_clip_with_words
from app.semantic import infer_profile, rerank
from app.transcriber import is_whisper_available, transcribe_clip_range, transcribe_source, transcribe_ranges, release_models
from app.dev_settings import settings as developer_settings, log
from app import model_manager, advanced_models as am
from app.database import Store
from app.source_cache import youtube_id
from app.intelligence import discover, merge_candidates, segments_for, clip_from_range
from app.diarization import diarize, speaker_for
from app import diarization as dia
from app import ai_first, transcript_quality, visual_review
from app.diagnostic_report import REPORT_NAME, build_report, snapshot_candidate

_JOBS_LOCK = threading.RLock()
_JOBS: dict[str, VideoJob] = {}
_CANCEL: dict[str, threading.Event] = {}
_SPEAKER_CANCEL: dict[str, threading.Event] = {}
_SPEAKER_BUSY={"pending","running","cancelling"}
_BUSY={'queued','downloading','analyzing','rendering','cancelling'}

class JobConflict(ValueError): pass

def ensure_idle():
    from app.dependency_manager import restart_required
    if restart_required(): raise JobConflict("Dependency changes require a ClipForge restart before starting another task.")
    load_all_jobs()
    if model_manager.busy() or any(j.status in _BUSY or j.speaker.get("status") in _SPEAKER_BUSY for j in _JOBS.values()): raise JobConflict("Another job or developer task is active.")

def _job_file(job_id):
    if not re.fullmatch(r'[a-f0-9]{8,32}',job_id): raise ValueError('Invalid job ID')
    return JOBS_DIR / f'{job_id}.json'

def atomic_write(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temp.write_text(text,encoding='utf-8'); os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)

def store(): return Store(JOBS_DIR)

def _save_job(job):
    _job_file(job.job_id)  # validate identifier for legacy paths and exports
    store().save(job)

def _recover(job):
    if job.status in _BUSY:
        job.status='interrupted'; job.message='Interrupted by previous shutdown. Retry rendering or re-import.'
        for c in job.clips:
            if c.render_status in ('queued','rendering'): c.render_status='error'; c.render_error='Interrupted'
        _save_job(job)
    if job.speaker.get("status") in _SPEAKER_BUSY:
        job.speaker={**job.speaker,"status":"interrupted","stage":"Speaker analysis interrupted; retry available"}; _save_job(job)
    return job

def get_job(job_id):
    with _JOBS_LOCK:
        _job_file(job_id)
        if job_id not in _JOBS:
            db=store(); job=db.load(job_id)
            if job is None:
                db.migrate(); job=db.load(job_id)
            if job is not None: _JOBS[job_id]=_recover(job)
        return _JOBS.get(job_id)

def load_all_jobs():
    with _JOBS_LOCK:
        db=store(); db.migrate()
        ids=db.ids()
        for jid in ids:
            if jid not in _JOBS:
                job=db.load(jid)
                if job is not None: _JOBS[jid]=_recover(job)
        return [_JOBS[jid] for jid in ids if jid in _JOBS]

def _update_job(job_id, **fields):
    with _JOBS_LOCK:
        job=_JOBS[job_id]
        if fields.get("status") and fields["status"]!=job.status: log("Job",fields.get("message",fields["status"]))
        for k,v in fields.items(): setattr(job,k,v)
        _save_job(job)
        return job

def _check_cancel(job_id):
    if _CANCEL[job_id].is_set(): raise RenderCancelled('Cancelled by user')

def _warning(job_id,msg):
    log("Job",msg,"WARNING")
    with _JOBS_LOCK:
        if str(msg)[:500] not in _JOBS[job_id].warnings: _JOBS[job_id].warnings.append(str(msg)[:500]); _save_job(_JOBS[job_id])

def create_analysis_job(req: AnalyzeRequest, local_path=None, local_title=None, source_info=None):
    if not req.authorized: raise ValueError('Confirm you own the video or have permission to edit it.')
    jid=uuid.uuid4().hex[:12]
    job=VideoJob(pipeline=req.pipeline,job_id=jid,url=req.url,video_id='',title=local_title or 'Fetching video...',content_type=req.content_type,status='analyzing' if local_path else 'downloading',progress=3,message='Preparing source...',use_whisper=req.use_whisper,whisper_model=req.whisper_model,authorized=req.authorized,analysis_mode=req.analysis_mode,ai_discovery=req.ai_discovery,analysis_prompt=req.analysis_prompt,speaker_diarization=req.speaker_diarization,num_speakers=req.num_speakers,speaker={"status":"pending","stage":"Waiting for clip discovery"} if req.speaker_diarization else {},source_resolution=None if local_path else req.source_resolution,transfer={"phase":"local" if local_path else "preparing"})
    job.fresh_transcription=req.fresh_transcription
    if source_info: job.analysis_source_job=source_info.get('source_job')
    with _JOBS_LOCK:
        ensure_idle(); _JOBS[jid]=job; _CANCEL[jid]=threading.Event(); _SPEAKER_CANCEL[jid]=threading.Event(); _save_job(job)
        log("Job",f"Started analysis {jid}")
    args=(jid,req,local_path,local_title)
    threading.Thread(target=_run_analysis_worker,args=args+(source_info,) if source_info else args,daemon=True).start()
    return job

def merge_ranges(ranges):
    merged=[]
    for a,b in sorted(ranges):
        if b<=a: continue
        if merged and a<=merged[-1][1]: merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else: merged.append((a,b))
    return merged


def _finish_ai_analysis(jid,req,captions,path,model,quality,refresh=False):
    ranges={'Removing promotional content':(79,81),'Summarizing video':(81,83),'Identifying video type':(79,81),'Mapping topics':(83,86),'Reconciling story map':(86,88),'Discovering stories and clips':(88,94),'Recovering candidates':(94,95),'Reviewing visual context':(95,97),'Evaluating clips':(95,98),'Merging and ranking':(98,99)}
    started=time.time(); clock=time.monotonic(); last_stage=None
    def ai_progress(stage,done,total,device,metrics):
        nonlocal clock,last_stage
        _check_cancel(jid)
        if stage!=last_stage:log('Analysis',stage);clock=time.monotonic();last_stage=stage
        low,high=ranges[stage]; ratio=min(1,max(0,done/total)) if total else 0
        with _JOBS_LOCK:
            job=_JOBS[jid];job.progress=max(job.progress,int(low+(high-low)*ratio));job.message=stage
            job.analysis=dict(stage=stage,device=device,processed_seconds=done,total_seconds=total,percent=round(ratio*100,1),eta_seconds=round((time.monotonic()-clock)*(total-done)/done,1) if 0<done<total else None,speed=None,stage_elapsed=round(time.monotonic()-clock,1),started_at=started,updated_at=time.time(),unit='batches',**metrics);_save_job(job)
    job=_JOBS[jid]
    visual=(lambda ranges:visual_review.review_candidates(path,model,req.visual_model.strip(),ranges,check=lambda:_check_cancel(jid),progress=ai_progress,warn=lambda msg:_warning(jid,msg))) if req.visual_model.strip() else None
    kwargs=dict(check=lambda:_check_cancel(jid),progress=ai_progress,warn=lambda msg:_warning(jid,msg),visual=visual,quality=quality)
    if refresh:kwargs['refresh']=True
    from app.worker_models import EDITOR_MODEL
    if model==EDITOR_MODEL:
        prefs=developer_settings();roles=prefs.worker_roles()
        if not set(roles.values())<=am.installed_ollama():raise ValueError('A selected worker model is missing. Install it or restore default worker assignments in Developer.')
        def checkpoint(result):
            _check_cancel(jid)
            for rank,c in enumerate(result['clips'],1):
                c.index=rank;c.preview_url=f'/api/jobs/{jid}/video#t={c.start},{c.end}';c.discovery_snapshot=snapshot_candidate(c)
            _update_job(jid,clips=result['clips'],ai_proposals=result['proposals'],ai_profile=result['profile'],topics=result['topics'],ai_category=result['category'],ai_failed_batches=result['failed_batches'],story_coverage=result['coverage'])
        _update_job(jid,ai_model_used=roles['editor'])
        kwargs.update(roles=roles,advanced=prefs.advanced_fallback,checkpoint=checkpoint)
    result=ai_first.analyze(captions,job.duration,job.title,model,req.analysis_prompt,req.min_duration,req.max_duration,**kwargs)
    clips=result['clips']
    for rank,c in enumerate(clips,1):
        c.index=rank;c.preview_url=f'/api/jobs/{jid}/video#t={c.start},{c.end}';c.discovery_snapshot=snapshot_candidate(c)
    _check_cancel(jid)
    if developer_settings().release_after_job:model_manager.release_all()
    with _JOBS_LOCK:
        _check_cancel(jid)
        # Keep the reservation while the report is written.
        _update_job(jid,clips=clips,ai_proposals=result.get('proposals'),ai_profile=result.get('profile',{}),topics=result['topics'],ai_category=result['category'],ai_failed_batches=result['failed_batches'],story_coverage=result.get('coverage',[]))
        report=_write_diagnostic_report(job,[],'analysis-only')
        _update_job(jid,status='ready' if clips or not result['failed_batches'] else 'error',progress=100,analysis={**job.analysis,'stage':'Analysis complete','percent':100,'finished_at':time.time(),'eta_seconds':None},message=f'Found {len(clips)} AI candidates across {len(result["topics"])} topics. Review before rendering.'+(' Some AI batches failed; use Retry AI analysis.' if result['failed_batches'] else ''),**report)
    _SPEAKER_CANCEL.pop(jid,None)


def retry_ai_analysis(jid,req):
    # Clone the project to preserve the original candidate decisions and exports.
    with _JOBS_LOCK:
        source=get_job(jid)
        if not source:raise ValueError('Project not found.')
        ensure_idle()
        if source.pipeline!='ai_first' or not source.authorized or not source.full_transcript_ready:raise ValueError('A completed, authorized AI-first transcript is required.')
        captions=store().transcript(jid)
        if not captions:raise ValueError('No saved transcript available.')
        path=Path(source.video_path or '')
        if not path.is_file():raise ValueError('Original media file is missing.')
        model=am.ollama_model()
        if not model:raise ValueError('Install the required ClipForge worker models and start Ollama first.')
        new_id=uuid.uuid4().hex[:12]
        job=VideoJob(pipeline='ai_first',job_id=new_id,url=source.url,video_id=source.video_id,title=source.title,channel=source.channel,duration=source.duration,thumbnail=source.thumbnail,video_path=str(path),video_stream_url=f'/api/jobs/{new_id}/video',authorized=True,status='analyzing',progress=79,message='Reusing saved transcript; retrying AI analysis',whisper_model=source.whisper_model,asr_device=source.asr_device,full_transcript_ready=True,transcript_ranges=source.transcript_ranges,transcript_quality=source.transcript_quality,ai_discovery=True,analysis_mode='full',analysis_prompt=req.analysis_prompt,visual_model=req.visual_model,ai_model_used=model,transfer={'phase':'local'},analysis_source_job=jid)
        _save_job(job);store().save_transcript(new_id,captions);_JOBS[new_id]=job;_CANCEL[new_id]=threading.Event()
    def worker():
        try:
            release_models();dia.release();_finish_ai_analysis(new_id,req,captions,path,model,source.transcript_quality,refresh=not req.reuse_worker_cache)
        except Exception as exc:
            _analysis_failure(new_id,exc)
    threading.Thread(target=worker,daemon=True).start()
    return job


def _analysis_failure(jid,exc):
    from app.diagnostic_report import redact
    cancelled=_CANCEL[jid].is_set() or isinstance(exc,RenderCancelled)
    if developer_settings().release_after_job:model_manager.release_all()
    with _JOBS_LOCK:
        job=_JOBS[jid];error=redact(str(exc))[:1000]
        report=_write_diagnostic_report(job,[],'analysis-cancelled' if cancelled else 'analysis-error',error)
        _update_job(jid,status='cancelled' if cancelled else 'error',message='Analysis cancelled' if cancelled else 'Analysis failed: '+error,error=None if cancelled else error,**report)


def refresh_diagnostic(jid):
    with _JOBS_LOCK:
        job=get_job(jid)
        if not job:raise ValueError('Project not found.')
        _editable(job)
        if not job.full_transcript_ready:raise ValueError('No complete transcript available.')
        if job.report_ready and (EXPORTS_DIR/jid/REPORT_NAME).is_file():return job
        return _update_job(jid,**_write_diagnostic_report(job,[],'analysis-only',job.error))


def source_metadata(row,key=None):
    return dict(video_id=key or row.get('video_id') or Path(row['path']).stem,title=row['title'],channel=row['channel'],duration=row['duration'],thumbnail=row['thumbnail'],video_path=Path(row['path']),heatmap=[],captions=[])


def fresh_analysis(jid,req):
    with _JOBS_LOCK:
        source=get_job(jid)
        if not source or not source.authorized or not source.video_path or not Path(source.video_path).is_file():
            raise ValueError('An authorized, available source video is required.')
        ensure_idle()
        if not req.authorized: raise ValueError('Confirm source rights before reusing a video.')
        req=req.model_copy(update={'url':source.url,'fresh_transcription':True,'pipeline':'ai_first','use_whisper':True,'ai_discovery':True,'analysis_mode':'full'})
        info=source_metadata(dict(path=source.video_path,title=source.title,channel=source.channel,duration=source.duration,thumbnail=source.thumbnail,video_id=source.video_id))
        info['source_job']=jid
        return create_analysis_job(req,Path(source.video_path),source.title,info)


def delete_project(jid):
    with _JOBS_LOCK:
        job=get_job(jid)
        if not job: raise ValueError('Project not found.')
        ensure_idle(); _editable(job)
        # Cascades clips/transcript; source and exports are deliberately retained.
        store().delete(jid)
        _JOBS.pop(jid,None); _CANCEL.pop(jid,None); _SPEAKER_CANCEL.pop(jid,None)
        log('Projects',f'Deleted project {jid}; source media and exports retained')
        return {'job_id':jid,'deleted':True,'source_preserved':True,'exports_preserved':True}


def _run_analysis_worker(jid,req,local_path=None,local_title=None,source_info=None):
    try:
        last_save=0.0
        def dl(pct,msg):
            _check_cancel(jid)
            if msg!=_JOBS[jid].message: log("Transfer",msg)
            with _JOBS_LOCK:
                job=_JOBS[jid]; job.progress=max(job.progress,pct); job.message=msg
        def transfer(metrics):
            nonlocal last_save
            _check_cancel(jid)
            with _JOBS_LOCK:
                job=_JOBS[jid]; job.transfer=metrics
                now=time.monotonic()
                if now-last_save>=0.8 or metrics.get('phase')!='downloading':
                    _save_job(job); last_save=now
        cached=None
        if not local_path and req.pipeline=='ai_first':
            key=youtube_id(req.url)
            if key: cached=store().cached_youtube(key,req.source_resolution)
        if cached:
            info=source_metadata(cached,key)
            dl(48,f'Reusing cached YouTube source ({cached["resolution"]}p download setting)')
            transfer({'phase':'local','cache_hit':True,'output_bytes':cached['size']})
            _update_job(jid,source_resolution=cached['resolution'])
        elif source_info:
            info=source_info
        else:
            info=local_video_info(local_path,local_title or local_path.name) if local_path else download_youtube_video(req.url,jid,dl,req.source_resolution,transfer,include_heatmap=False) if req.pipeline=='ai_first' else download_youtube_video(req.url,jid,dl,req.source_resolution,transfer)
        _check_cancel(jid)
        path=Path(info['video_path']); duration=float(info['duration'])
        if not 2<=duration<=14400: raise ValueError('Source must be between 2 seconds and 4 hours.')
        _update_job(jid,video_id=info['video_id'],title=info['title'],channel=info['channel'],duration=duration,thumbnail=info['thumbnail'],video_path=str(path),video_stream_url=f'/api/jobs/{jid}/video',has_heatmap=bool(info['heatmap']) and req.pipeline!='ai_first',status='analyzing',progress=52,message='Preparing full transcription' if req.pipeline=='ai_first' else 'Scanning audio energy...')
        stage_clock=time.monotonic(); started=time.time(); stage_name=''; last_report=0.; previous_device=''; rate_clock=stage_clock; rate_base=0.
        def analysis(stage, done=0., total=None, device='', low=52, high=80):
            nonlocal stage_clock,stage_name,last_report,previous_device,rate_clock,rate_base
            _check_cancel(jid); now=time.monotonic(); changed=(stage!=stage_name or device!=previous_device)
            if stage!=stage_name: stage_clock=now; stage_name=stage; log("Analysis",stage)
            if changed or done<rate_base: rate_clock=now; rate_base=done; previous_device=device
            elapsed=max(0.,now-stage_clock); ratio=min(1.,max(0.,done/total)) if total else None
            speed=(done-rate_base)/max(.001,now-rate_clock) if now-rate_clock>=1 and done>rate_base else None
            eta=(total-done)/speed if total and speed and done<total else None
            metrics=dict(stage=stage,device=device,processed_seconds=round(done,2) if total else None,total_seconds=round(total,2) if total else None,percent=round(ratio*100,1) if ratio is not None else None,eta_seconds=round(eta,1) if eta is not None else None,speed=round(speed,2) if speed is not None else None,stage_elapsed=round(elapsed,1),started_at=started,updated_at=time.time())
            with _JOBS_LOCK:
                job=_JOBS[jid]; job.analysis=metrics; job.progress=max(job.progress,int(low+(high-low)*(ratio or 0))); job.message=stage
                if device.startswith(('NVIDIA CUDA','CPU INT8')): job.asr_device=device
                if changed or now-last_report>=1 or ratio==1:
                    _save_job(job); last_report=now
        if req.pipeline=='ai_first':
            model=am.ollama_model()
            if not model: raise ValueError('Configure and download an Ollama model in Developer before AI-first analysis.')
            _update_job(jid,ai_model_used=model)
            if not is_whisper_available(): raise ValueError('Install the speech recognition model in Developer first.')
            dia.release(); am.release_ollama()
            label='Transcribing full source'
            analysis(label,0,duration,'Preparing speech recognition',52,76)
            captions=transcribe_ranges(path,[(0.,duration)],req.whisper_model,fast=False,check_cancel=lambda:_check_cancel(jid),progress=lambda d,t,dev:analysis(label,d,t,dev,52,76) if dev.startswith(('NVIDIA CUDA','CPU INT8','Cache')) else analysis(dev,device='Speech recognition setup',low=52,high=52),**({'refresh':True} if req.fresh_transcription else {}))
            _check_cancel(jid); store().save_transcript(jid,captions)
            _update_job(jid,full_transcript_ready=True,transcript_ranges=[(0.,duration)],progress=76,visual_model=req.visual_model.strip())
            analysis('Checking transcript quality',device='CPU · ASR validation',low=76,high=76)
            captions,quality=transcript_quality.recover(path,captions,duration,req.whisper_model,check=lambda:_check_cancel(jid),progress=lambda d,t,dev:analysis('Recovering transcript',d,t,dev,76,79),warn=lambda msg:_warning(jid,msg),**({'refresh':True} if req.fresh_transcription else {}))
            _check_cancel(jid);store().save_transcript(jid,captions)
            _update_job(jid,transcript_quality=quality,progress=79)
            release_models()
            _finish_ai_analysis(jid,req,captions,path,model,quality,refresh=req.fresh_transcription)
            return
        analysis('Scanning audio energy',0,duration,'CPU · FFmpeg',52,56)
        energy=compute_audio_energy_curve(path,duration,progress=lambda d,t:analysis('Scanning audio energy',d,t,'CPU · FFmpeg',52,56),check_cancel=lambda:_check_cancel(jid))
        _check_cancel(jid); captions=info['captions']; profile=infer_profile(info['title'],captions) if req.content_type=='auto' else req.content_type
        model=am.ollama_model() if (req.use_semantic or req.ai_discovery) else ''
        _update_job(jid,ai_model_used=model or None)
        if req.ai_discovery and not model: _warning(jid,'AI discovery requires a configured local Ollama model; using heuristic candidates.')
        shortlist=None; ranges=[]
        if req.use_whisper:
            # A preloaded GPU speaker worker or Ollama model must not compete with Whisper.
            dia.release()
            if am.loaded_ollama(): am.release_ollama()
            if not is_whisper_available(): _warning(jid,'Faster-Whisper is not installed; using available source captions or energy only.')
            else:
                try:
                    if req.analysis_mode=='fast':
                        analysis('Selecting promising windows',device='CPU',low=56,high=57)
                        shortlist=generate_candidate_clips(duration,info['title'],info['heatmap'],energy,captions,profile,min(25,req.max_clips+2),req.min_duration,req.max_duration)
                        ranges=merge_ranges([(max(0,c.start-3),min(duration,c.end+3)) for c in shortlist])
                    else: ranges=[(0.,duration)]
                    total=sum(b-a for a,b in ranges)
                    label='Transcribing shortlisted windows' if req.analysis_mode=='fast' else 'Transcribing full source'
                    analysis(label,0,total,'Preparing Faster-Whisper',57,81)
                    full=transcribe_ranges(path,ranges,req.whisper_model,fast=req.analysis_mode=='fast',check_cancel=lambda:_check_cancel(jid),progress=lambda d,t,dev:analysis(label,d,t,dev,57,81) if dev.startswith(('NVIDIA CUDA','CPU INT8','Cache')) else analysis(dev,device='Faster-Whisper setup',low=57,high=57))
                    if full: captions=full
                    _update_job(jid,full_transcript_ready=req.analysis_mode=='full',transcript_ranges=ranges)
                except RenderCancelled: raise
                except Exception as e:
                    if developer_settings().device=='cuda': raise
                    _warning(jid,'Faster-Whisper unavailable: '+str(e)); shortlist=None; ranges=[]
        _check_cancel(jid)
        profile=infer_profile(info['title'],captions) if req.content_type=='auto' else req.content_type
        analysis('Ranking candidate clips',device='CPU',low=82,high=85)
        _update_job(jid,content_type=profile)
        store().save_transcript(jid,captions)
        if shortlist is not None:
            from app.models import WordTiming
            from app.scorer import HOOK_PATTERNS
            for c in shortlist:
                words=[WordTiming(**w) for seg in captions if seg['end']>c.start and seg['start']<c.end for w in seg.get('words',[]) if w['end']>c.start and w['start']<c.end]
                text=' '.join(w.word for w in words) or ' '.join(seg['text'] for seg in captions if seg['end']>c.start and seg['start']<c.end)
                refine_clip_with_words(c,text,words,info['title'])
                if text:
                    c.hook_score=min(1.,len(HOOK_PATTERNS.findall(text))*.13+(.15 if '?' in text else 0))
                    c.score=round(.8*c.score+20*c.hook_score)
            clips=sorted(shortlist,key=lambda c:c.score,reverse=True)
        else:
            clips=generate_candidate_clips(duration,info['title'],info['heatmap'],energy,captions,profile,min(25,req.max_clips*2) if model else req.max_clips,req.min_duration,req.max_duration)
        if model:
            release_models(); dia.release()
        if model and req.use_semantic:
            try:
                analysis('Local AI semantic review',device='Ollama (device managed by Ollama)',low=86,high=92)
                clips=rerank(clips,captions,model,lambda:_check_cancel(jid),progress=lambda d,t:analysis('Local AI semantic review',d,t,'Ollama (device managed by Ollama)',86,92),custom_prompt=req.analysis_prompt)
            except RenderCancelled: raise
            except Exception as e: _warning(jid,'Semantic AI unavailable; using heuristic ranking: '+str(e))
        if model and req.ai_discovery:
            try:
                if not captions: raise ValueError('No transcript available')
                analysis('AI transcript discovery',device='Ollama (device managed by Ollama)',low=92,high=98)
                ai=discover(captions,duration,info['title'],model,req.analysis_prompt,req.min_duration,req.max_duration,check_cancel=lambda:_check_cancel(jid),progress=lambda d,t:analysis('AI transcript discovery',d,t,'Ollama (device managed by Ollama)',92,98))
                if ai: clips=merge_candidates(clips,ai,req.max_clips)
                else: _warning(jid,'AI discovery returned no valid additional candidates.')
            except RenderCancelled: raise
            except Exception as e: _warning(jid,'AI discovery unavailable; retained existing candidates: '+str(e))
        clips=clips[:req.max_clips]
        for rank,c in enumerate(clips,1): c.index=rank; c.preview_url=f'/api/jobs/{jid}/video#t={c.start},{c.end}'
        _check_cancel(jid)
        # Publish clips and persist transcript before optional speaker inference.
        with _JOBS_LOCK:
            _check_cancel(jid)
            job=_JOBS[jid]
            event=_SPEAKER_CANCEL.setdefault(jid,threading.Event())
            run_speaker=req.speaker_diarization and bool(captions) and not event.is_set()
            if req.speaker_diarization:
                job.speaker={'status':'pending','stage':'Waiting for speaker worker'} if run_speaker else {'status':'skipped','stage':'Skipped' if event.is_set() else 'No transcript available'}
                job.num_speakers=req.num_speakers
            # Keep reservation until all GPU models have been released.
            if developer_settings().release_after_job and not run_speaker: model_manager.release_all()
            for c in clips: c.discovery_snapshot=snapshot_candidate(c)
            _update_job(jid,clips=clips,status='ready',progress=100,analysis={**job.analysis,'stage':'Analysis complete','device':job.asr_device or 'CPU · scoring','eta_seconds':None,'percent':100,'finished_at':time.time()},message=f'Found {len(clips)} candidates. Review before rendering.')
        if run_speaker:
            try: _run_speaker_worker(jid)
            except Exception as exc:
                _warning(jid,'Speaker worker cleanup failed: '+str(exc))
                _update_job(jid,speaker={'status':'error','stage':'Speaker worker failed; clips preserved','error':str(exc)[:500]})
        else:
            _SPEAKER_CANCEL.pop(jid,None)
    except Exception as e:
        cancelled=_CANCEL[jid].is_set() or isinstance(e,RenderCancelled)
        metrics=dict(_JOBS[jid].transfer)
        if metrics.get('phase') not in ('local','complete'):
            metrics.update(phase='stopped',speed_bps=None,eta_seconds=None)
        if developer_settings().release_after_job: model_manager.release_all()
        if _JOBS[jid].speaker.get('status') in _SPEAKER_BUSY: _update_job(jid,speaker={'status':'skipped','stage':'Analysis did not complete'})
        _SPEAKER_CANCEL.pop(jid,None)
        if not cancelled:
            from app import dependency_manager as dm
            for package,hint in dm.hints([{'message':str(e)}]).items():
                log('Dependencies',f'{package} installed: {dm.installed(package) or "missing"}. {hint}', 'WARNING')
        if _JOBS[jid].pipeline=='ai_first' and _JOBS[jid].full_transcript_ready:
            _analysis_failure(jid,e)
        else:
            _update_job(jid,status='cancelled' if cancelled else 'error',message='Analysis cancelled' if cancelled else f'Analysis failed: {e}',error=None if cancelled else str(e),transfer=metrics)

def _run_speaker_worker(jid):
    job=get_job(jid); event=_SPEAKER_CANCEL.setdefault(jid,threading.Event())
    started=time.time(); stage_started=time.monotonic(); previous=''; base=0; last_save=0; state={}
    ranges=merge_ranges([(max(0,c.start-1),min(job.duration,c.end+1)) for c in job.clips if c.status==ClipStatus.accepted]) if job.pipeline=='ai_first' else None
    media_duration=sum(b-a for a,b in ranges) if ranges is not None else job.duration
    def check():
        if event.is_set(): raise RenderCancelled('Speaker identification skipped')
    def progress(data):
        nonlocal stage_started,previous,base,last_save,state
        check(); now=time.monotonic(); stage=data['stage']; changed=stage!=previous or data.get('device')!=state.get('device')
        done=data.get('completed'); total=data.get('total')
        if changed: stage_started=now; previous=stage; base=done or 0; log('Speaker',stage+' · '+str(data.get('device','')))
        elapsed=now-stage_started
        speed=(done-base)/elapsed if done is not None and done>base and elapsed>=.5 else None
        state=dict(status='running',stage=stage,device=data.get('device',''),completed=done,total=total,percent=round(100*done/total,1) if total and done is not None else None,speed=round(speed,2) if speed else None,media_speed=round(speed*media_duration/total,2) if speed and total and total>1 else None,eta_seconds=round((total-done)/speed,1) if speed and total and done<total else None,stage_elapsed=elapsed,started_at=started,updated_at=time.time())
        with _JOBS_LOCK:
            check(); job.speaker=state
            if changed or now-last_save>=.8 or done==total: _save_job(job); last_save=now
    final={}
    try:
        check(); progress({'stage':'Releasing competing AI models','device':'Preparing'})
        release_models(); am.release_ollama(); check()
        captions=store().transcript(jid) or []
        turns=diarize(Path(job.video_path),job.duration,check,progress=progress,num_speakers=job.num_speakers,**({'ranges':ranges} if ranges is not None else {}))
        check()
        # Keep chronological transcript IDs stable while the user is editing clips.
        labeled=[{**seg,'speaker':speaker_for(seg['start'],seg['end'],turns)} for seg in captions]
        with _JOBS_LOCK:
            check(); store().save_transcript(jid,labeled)
            final=dict(status='done',stage='Speaker identification complete',percent=100,speakers=len({t[2] for t in turns}),ranges=ranges,speed=round(media_duration/max(.001,time.time()-started),2),speed_unit='x real time')
    except RenderCancelled: final=dict(status='skipped',stage='Speaker identification skipped')
    except Exception as e:
        final=dict(status='error',stage='Speaker identification failed',error=str(e)[:500]); _warning(jid,'Speaker diarization unavailable: '+str(e))
    finally:
        if developer_settings().release_after_job or final.get('status')!='done':
            try: dia.release()
            except Exception as exc: log('Speaker','Worker release: '+str(exc),'WARNING')
        with _JOBS_LOCK:
            job.speaker={**state,**final,'started_at':started,'finished_at':time.time(),'eta_seconds':None,'media_speed':None}; _save_job(job)
            _SPEAKER_CANCEL.pop(jid,None)


def skip_speaker(jid):
    with _JOBS_LOCK:
        job=get_job(jid)
        if not job or job.speaker.get('status') not in ('pending','running','cancelling'): raise JobConflict('No active speaker task')
        _SPEAKER_CANCEL.setdefault(jid,threading.Event()).set()
        if job.status in _BUSY:
            job.speaker={'status':'skipped','stage':'Speaker identification skipped'}
        else: job.speaker={**job.speaker,'status':'cancelling','stage':'Skipping speaker identification'}
        _save_job(job); return job


def start_speaker(jid,num_speakers=None):
    with _JOBS_LOCK:
        job=get_job(jid); ensure_idle()
        if not job or not job.authorized or not job.video_path or not Path(job.video_path).is_file() or not store().transcript(jid): raise ValueError('An authorized source and saved transcript are required.')
        if job.status not in ('ready','done','partial'): raise JobConflict('Finish clip discovery first.')
        if job.pipeline=='ai_first' and not any(c.status==ClipStatus.accepted for c in job.clips): raise ValueError('Accept and finalize clips before identifying speakers.')
        if not am.speaker_path(): raise ValueError('Community-1 is optional. Download it in Developer before identifying speakers.')
        job.num_speakers=num_speakers; job.speaker_diarization=True; job.speaker={'status':'pending','stage':'Starting speaker identification'}
        _SPEAKER_CANCEL[jid]=threading.Event(); _save_job(job)
        threading.Thread(target=_run_speaker_worker,args=(jid,),daemon=True).start(); return job

def _editable(job):
    if job.status in _BUSY or (job.pipeline=='ai_first' and job.speaker.get('status') in _SPEAKER_BUSY): raise JobConflict('Job is busy; wait or cancel before changing clips.')

def _invalidate_speaker(job):
    if job.pipeline=='ai_first' and job.speaker.get('status')=='done':
        job.speaker={'status':'stale','stage':'Accepted ranges changed; rerun speakers if needed'}
        rows=store().transcript(job.job_id)
        if rows is not None: store().save_transcript(job.job_id,[{k:v for k,v in r.items() if k!='speaker'} for r in rows])


def update_clip(job_id,clip_id,patch: ClipUpdateRequest):
    with _JOBS_LOCK:
        job=get_job(job_id)
        if not job: return None
        _editable(job)
        clip=next((c for c in job.clips if c.id==clip_id),None)
        if not clip: return None
        start=clip.start if patch.start is None else patch.start
        end=clip.end if patch.end is None else patch.end
        if not 0<=start<end<=job.duration or not 1<=end-start<=180: raise ValueError('Clip must be within source duration and 1–180 seconds long.')
        overrides_changed='caption_overrides' in patch.model_fields_set
        if overrides_changed and patch.caption_overrides is not None:
            from app.caption_text import roman_text
            last=start
            for cue in patch.caption_overrides:
                if not start<=cue.start<cue.end<=end or cue.start<last or cue.end-cue.start<.06:
                    raise ValueError('Caption cues must be ordered, non-overlapping, at least 0.06s, and inside the clip.')
                if not cue.word.strip() or len(cue.word)>180:
                    raise ValueError('Caption text must contain 1–180 characters.')
                cue.word=roman_text(cue.word)
                if not cue.word: raise ValueError('Use Hindi or English text in captions.')
                last=cue.end
        changed=(start,end)!=(clip.start,clip.end)
        if changed:
            clip.start,clip.end,clip.duration=start,end,end-start
            clip.preview_url=f'/api/jobs/{job_id}/video#t={start},{end}'
            from app.models import WordTiming
            transcript=store().transcript(job_id)
            covered=job.full_transcript_ready or any(a<=start and end<=b for a,b in job.transcript_ranges)
            if transcript is not None and (covered or not job.use_whisper):
                segs=[s for s in transcript if s['end']>start and s['start']<end]
                clip.words=[WordTiming(**w) for s in segs for w in s.get('words',[]) if w['end']>start and w['start']<end]
                clip.transcript_preview=' '.join(s['text'] for s in segs)[:420]
            else: clip.words=[]; clip.transcript_preview=''
        if (changed and clip.status==ClipStatus.accepted) or (patch.status is not None and (clip.status==ClipStatus.accepted)!=(patch.status==ClipStatus.accepted)): _invalidate_speaker(job)
        if overrides_changed: clip.caption_overrides=patch.caption_overrides
        elif changed and clip.caption_overrides is not None:
            clip.caption_overrides=[cue.model_copy(update={'start':max(start,cue.start),'end':min(end,cue.end)}) for cue in clip.caption_overrides if min(end,cue.end)-max(start,cue.start)>=.06]
        for k in ('status','title_idea','hook_text'):
            v=getattr(patch,k)
            if v is not None: setattr(clip,k,v)
        if changed or overrides_changed or patch.hook_text is not None or patch.title_idea is not None:
            clip.render_status='idle'; clip.export_url=None; clip.export_path=None; clip.render_progress=0; clip.render_details=None
        _save_job(job); return clip

def batch_update_status(job_id,clip_ids,status):
    with _JOBS_LOCK:
        job=get_job(job_id)
        if not job:return None
        _editable(job)
        if not set(clip_ids)<= {c.id for c in job.clips}: raise ValueError('Unknown clip ID')
        if any(c.id in clip_ids and (c.status==ClipStatus.accepted)!=(status==ClipStatus.accepted) for c in job.clips): _invalidate_speaker(job)
        for c in job.clips:
            if c.id in clip_ids: c.status=status
        _save_job(job); return job

def start_render_job(job_id,req: RenderRequest):
    with _JOBS_LOCK:
        job=get_job(job_id)
        if not job or not job.video_path:return None
        _editable(job); ensure_idle()
        accepted={c.id for c in job.clips if c.status==ClipStatus.accepted}
        targets=set(req.clip_ids) if req.clip_ids is not None else accepted
        if not targets or not targets<=accepted: raise ValueError('Select valid accepted clips first.')
        ids=[c.id for c in job.clips if c.id in targets]
        for c in job.clips:
            if c.id in targets:
                if not 0<=c.start<c.end<=job.duration or not 1<=c.duration<=180: raise ValueError('Invalid clip timestamps')
                c.render_status='queued'; c.render_error=None; c.render_progress=0; c.export_url=None; c.export_path=None; c.render_stage='Queued'; c.encoder_used=''; c.encode_speed=0; c.eta_seconds=None; c.stage_times={}; c.render_details=None
        log("Render",f"Starting batch of {len(ids)} clips")
        _CANCEL[job_id]=threading.Event()
        job.status='rendering'; job.progress=0; job.error=None; job.report_ready=False; job.report_error=None; job.message=f'Rendering {len(ids)} clips...'; _save_job(job)
        threading.Thread(target=_run_render_worker,args=(job_id,ids,req.settings),daemon=True).start()
        return job

def _run_render_worker(jid,ids,settings:RenderSettings):
    job=get_job(jid); total=len(ids); success=0; asr_failed=False
    try:
        for i,cid in enumerate(ids):
            _check_cancel(jid)
            with _JOBS_LOCK:
                c=next(c for c in job.clips if c.id==cid); c.render_status='rendering'; job.message=f'Rendering {i+1}/{total}: {cid}'; _save_job(job)
            current_stage=''; stage_start=time.monotonic(); last_saved=0.
            def report(p):
                nonlocal last_saved
                with _JOBS_LOCK:
                    c.render_progress=p; job.progress=int((i+p/100)/total*100)
                    if time.monotonic()-last_saved>=2 or p==100:
                        _save_job(job); last_saved=time.monotonic()
            def stage(stage, **kw):
                nonlocal current_stage,stage_start
                with _JOBS_LOCK:
                    now=time.monotonic()
                    if stage!=current_stage:
                        log("Render",f"Clip {i+1}/{total}: {stage} {kw.get('encoder','')}")
                        if current_stage: c.stage_times[current_stage]=round(c.stage_times.get(current_stage,0)+now-stage_start,2)
                        current_stage=stage;stage_start=now
                    c.render_stage=stage
                    if 'encoder' in kw: c.encoder_used=kw['encoder']
                    if 'speed' in kw: c.encode_speed=kw['speed']
                    if 'eta' in kw: c.eta_seconds=kw['eta']
                    if stage!='Encoding': c.eta_seconds=None
                    if 'warning' in kw and kw['warning'] not in job.warnings: job.warnings.append(kw['warning']); log('Render',kw['warning'],'WARNING')
                    detail=f' · {c.encoder_used}' if stage=='Encoding' and c.encoder_used else ''
                    if c.eta_seconds is not None: detail+=f' · {c.encode_speed:.2f}x · ETA {c.eta_seconds:.0f}s (encoding only)'
                    job.message=f'Clip {i+1}/{total}: {stage}{detail}'
                    _save_job(job)
            try:
                if settings.burn_captions and c.caption_overrides is None and not c.words and job.use_whisper and is_whisper_available() and not asr_failed and not job.full_transcript_ready and not any(a<=c.start and c.end<=b for a,b in job.transcript_ranges):
                    stage('Transcribing clip')
                    try:
                        transcript,words=transcribe_clip_range(Path(job.video_path),c.start,c.end,(job.whisper_model if job.whisper_model in ('large-v3-turbo','hinglish-apex') else 'hinglish-apex'),fast=job.analysis_mode=='fast',check_cancel=lambda:_check_cancel(jid))
                        c.words=words; c.transcript_preview=transcript[:420]
                    except RenderCancelled: raise
                    except Exception as e:
                        if developer_settings().device=='cuda': raise
                        asr_failed=True; _warning(jid,'Caption generation failed; remaining per-clip retries skipped for this batch: '+str(e))
                _check_cancel(jid)
                out=render_short_clip(Path(job.video_path),jid,c,settings,progress_cb=report,cancel_event=_CANCEL[jid],stage_cb=stage)
                stage('Finished')
                with _JOBS_LOCK:
                    c.render_status='done'; c.export_path=str(out); c.export_url=f'/api/jobs/{jid}/exports/{cid}'; c.render_progress=100; success+=1; _save_job(job)
            except RenderCancelled: raise
            except Exception as e:
                log('Render',e,'ERROR')
                with _JOBS_LOCK: c.render_status='error'; c.render_error=str(e); _save_job(job)
        write_metadata(job)
        if developer_settings().release_after_job: model_manager.release_all()
        status='done' if success==total else 'partial' if success else 'error'
        report_fields=_write_diagnostic_report(job,ids,status)
        _update_job(jid,status=status,progress=100,message=f'Finished {success}/{total} Shorts.',error='All renders failed; see individual errors.' if not success else None,**report_fields)
    except Exception as e:
        cancelled=_CANCEL[jid].is_set() or isinstance(e,RenderCancelled)
        with _JOBS_LOCK:
            for c in job.clips:
                if c.render_status in ('queued','rendering'): c.render_status='cancelled' if cancelled else 'error'; c.render_error=str(e)
        if developer_settings().release_after_job: model_manager.release_all()
        status='cancelled' if cancelled else 'error'
        report_fields=_write_diagnostic_report(job,ids,status,str(e))
        _update_job(jid,status=status,message=str(e),error=None if cancelled else str(e),**report_fields)

def _write_diagnostic_report(job,ids,status,batch_error=None):
    # Diagnostics are best effort; a disk/report error must never invalidate an MP4.
    try:
        text=build_report(job,store().transcript(job.job_id),ids,status,batch_error)
        atomic_write(EXPORTS_DIR/job.job_id/REPORT_NAME,text)
        return {'report_ready':True,'report_error':None}
    except Exception:
        log('Render','Diagnostic report could not be saved','WARNING')
        return {'report_ready':False,'report_error':'Diagnostic report could not be saved. Check export folder permissions and available disk space.'}

def write_metadata(job):
    meta=[dict(clip_id=c.id,file=Path(c.export_path).name,title=c.title_idea,description=c.transcript_preview+'\n\n#shorts',duration=c.duration,score=c.score,published_id=c.published_id,metrics=c.metrics) for c in job.clips if c.render_status=='done' and c.export_path]
    atomic_write(EXPORTS_DIR/job.job_id/'shorts_metadata.json',json.dumps(meta,ensure_ascii=False,indent=2))

def cancel_job(jid):
    with _JOBS_LOCK:
        job=get_job(jid)
        if not job:return None
        if jid not in _CANCEL or job.status not in _BUSY: raise JobConflict('No active job')
        _CANCEL[jid].set(); _SPEAKER_CANCEL.setdefault(jid,threading.Event()).set(); job.status='cancelling'; job.message='Cancelling at next safe checkpoint...'; _save_job(job); return job

def create_bundle(jid):
    with _JOBS_LOCK:
        job=get_job(jid)
        if not job:return None
        _editable(job); folder=EXPORTS_DIR/jid; files=[Path(c.export_path) for c in job.clips if c.render_status=='done' and c.export_path and Path(c.export_path).is_file()]
        if not files: raise ValueError('No completed exports')
        write_metadata(job); out=folder/'shorts.zip'
        with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as z:
            for f in files: z.write(f,f.name)
            z.write(folder/'shorts_metadata.json','shorts_metadata.json')
        return out
