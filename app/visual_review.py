"""Optional local Ollama vision review. No implicit downloads."""
import base64, hashlib, json, subprocess, tempfile, time, os, uuid
from pathlib import Path
from app import advanced_models as am
from app.ai_first import request
from app.config import DATA_DIR, get_ffmpeg_exe
from app.process_utils import quiet_process_options


def extract_frame(path,t,check):
    with tempfile.TemporaryDirectory(prefix='clipforge_frame_') as d:
        out=Path(d)/'frame.jpg'
        cmd=[get_ffmpeg_exe(),'-nostdin','-v','error','-ss',f'{t:.3f}','-i',str(path),'-map','0:v:0','-frames:v','1','-vf','scale=512:512:force_original_aspect_ratio=decrease','-q:v','4','-y',str(out)]
        p=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**quiet_process_options()); started=time.monotonic()
        try:
            while p.poll() is None:
                check()
                if time.monotonic()-started>25:raise TimeoutError('Frame extraction timed out')
                time.sleep(.05)
            if p.returncode or not out.is_file():raise RuntimeError('Frame unavailable')
            return base64.b64encode(out.read_bytes()).decode('ascii')
        finally:
            if p.poll() is None:p.kill()
            p.wait()


def review_candidates(path,text_model,vision_model,ranges,*,check=lambda:None,progress=lambda *a:None,warn=lambda x:None,ask=request,extract=extract_frame,cache_dir=None):
    if not vision_model or not ranges:return {}
    check()
    if 'cloud' in vision_model.lower():warn('Visual review requires a local model, not a cloud tag.');return {}
    models=am.ollama_tags() or []
    tag=next((m for m in models if m.get('name',m.get('model'))==vision_model),None)
    if not tag:warn('Visual review skipped: selected vision model is not installed locally. No download attempted.');return {}
    try:
        info=am.request('/api/show',{'model':vision_model},timeout=10)
        if info.get('remote_host') or info.get('remote_model'):warn('Visual review requires a locally hosted model.');return {}
        if 'vision' not in info.get('capabilities',[]):warn('Visual review skipped: model does not advertise vision capability.');return {}
    except Exception:check();warn('Visual review skipped: unable to verify model capability.');return {}
    path=Path(path); stat=path.stat(); cache_dir=Path(cache_dir or DATA_DIR/'vision-review-cache');cache_dir.mkdir(parents=True,exist_ok=True)
    result={}; total=len(ranges); loaded=False
    try:
        for i,(a,b,start,end) in enumerate(ranges,1):
            check();progress('Reviewing visual context',i-1,total,'Ollama vision · sampled frames',{})
            key=hashlib.sha256(json.dumps(['v432',str(path.resolve()),stat.st_size,stat.st_mtime_ns,vision_model,tag.get('digest'),start,end]).encode()).hexdigest(); p=cache_dir/f'{key}.json'
            try:
                data=json.loads(p.read_text(encoding='utf-8'))
                if isinstance(data.get('observations'),str):
                    result[a,b]=data['observations'];progress('Reviewing visual context',i,total,'Cached visual review',{});continue
            except (OSError,ValueError,AttributeError):pass
            try:
                if not loaded:
                    am.release_ollama(text_model);loaded=True
                times=[start+(end-start)*fraction for fraction in (.12,.5,.88)]
                frames=[extract(path,t,check) for t in times]
                value=ask(vision_model,'Describe only visible evidence in the three chronological sampled frames. Note visual jokes, reactions, meaningful action, on-screen topic labels or transitions, if visible. Do not infer audio, unseen events or identity. Return {"observations":"brief description of visible evidence, or insufficient evidence"}. Frame source seconds: '+json.dumps(times),check,lambda metrics:progress('Reviewing visual context',i-1,total,'Ollama vision · sampled frames',metrics),images=frames)
                note=value.get('observations')
                if not isinstance(note,str):raise ValueError('Missing visual observations')
                result[a,b]=note[:600]; tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
                try:tmp.write_text(json.dumps({'observations':result[a,b]},ensure_ascii=False),encoding='utf-8');os.replace(tmp,p)
                finally:tmp.unlink(missing_ok=True)
            except Exception as exc:
                check();warn('Visual review failed for one candidate: '+type(exc).__name__+'; transcript review continues.')
            finally:progress('Reviewing visual context',i,total,'Ollama vision · sampled frames',{})
    finally:
        if loaded:am.release_ollama(vision_model)
    return result
