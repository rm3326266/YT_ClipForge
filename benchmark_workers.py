"""Opt-in local worker benchmark on a diagnostic TXT report or transcript JSON.

No video download, transcription, publishing or automatic model download.
Run with ClipForge closed so the benchmark has exclusive use of local worker weights.
"""
import argparse,json,re,time
from collections import defaultdict
from pathlib import Path
from app import ai_first, advanced_models as am
from app.modular_ai import run
from app.worker_models import DEFAULT_ROLES,AI_MODELS


def read_source(path):
    text=Path(path).read_text(encoding='utf-8-sig')
    if path.suffix.lower()=='.json':
        data=json.loads(text)
        if isinstance(data,list):return data,max(float(x['end']) for x in data),'Local transcript',{}
        return data['transcript'],float(data['duration']),data.get('title','Local transcript'),data.get('transcript_quality',{})
    section=text.split('3. COMPLETE ORIGINAL VIDEO TRANSCRIPT',1)[1].split('4. AI CONTENT ANALYSIS',1)[0]
    rows=[]
    for line in section.splitlines():
        match=re.match(r'^\[.*?\((\d+(?:\.\d+)?)–(\d+(?:\.\d+)?) s\)\] segment \d+(?: · [^:]+)?: (.*)$',line)
        if match:rows.append(dict(start=float(match[1]),end=float(match[2]),text=match[3]))
    if not rows:raise ValueError('No timestamped transcript rows found.')
    duration=re.search(r'^Duration: .*?\(([\d.]+) s\)',text,re.M)
    title=re.search(r'^Title: (.+)$',text,re.M)
    quality=re.search(r'^ASR quality and recovery: (.+)$',text,re.M)
    return rows,float(duration[1]) if duration else max(r['end'] for r in rows),title[1] if title else 'Local transcript',json.loads(quality[1]) if quality else {}


def evaluate(result,reference=None):
    stats=defaultdict(lambda:{'calls':0,'cached':0,'failures':0,'seconds':0.,'generated_tokens':0,'attempts':0})
    for row in result['profile'].get('worker_metrics',[]):
        group=stats[row['worker']];group['calls']+=1;group['cached']+=bool(row['cached']);group['failures']+=row['status']!='ok';group['seconds']+=row['seconds'];group['generated_tokens']+=row.get('generated_tokens') or 0;group['attempts']+=row['attempts']
    clips=[{'start':c.start,'end':c.end,'title':c.title_idea,'score':c.score,'review_required':c.quality_review.get('review_required',True)} for c in result['clips']]
    answer={'workers':dict(stats),'failed_batches':result['failed_batches'],'chapters':len(result['topics']),'candidate_count':len(clips),'recommended_count':sum(not c['review_required'] for c in clips),'clips':clips}
    if reference:
        # Optional human-labelled target intervals: report best IoU, not invented quality labels.
        def iou(a,b):return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))/max(.001,max(a['end'],b['end'])-min(a['start'],b['start']))
        answer['reference_matches']=[{**r,'best_clip_iou':round(max((iou(r,c) for c in clips),default=0),3)} for r in reference]
    return answer


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--out',type=Path,default=Path('worker-benchmark.json'));p.add_argument('--editor',choices=AI_MODELS,default=DEFAULT_ROLES['editor']);p.add_argument('--ad-model',choices=AI_MODELS,default=DEFAULT_ROLES['ads']);p.add_argument('--summary-model',choices=AI_MODELS,default=DEFAULT_ROLES['summary']);p.add_argument('--topic-model',choices=AI_MODELS,default=DEFAULT_ROLES['topics']);p.add_argument('--reuse-cache',action='store_true');p.add_argument('--reference',type=Path,help='Optional JSON list of human-reviewed {start,end,title} intervals');args=p.parse_args()
    roles={'ads':args.ad_model,'summary':args.summary_model,'topics':args.topic_model,'editor':args.editor}
    missing=set(roles.values())-am.installed_ollama()
    if missing:raise SystemExit('Install these models through ClipForge first: '+', '.join(sorted(missing)))
    rows,duration,title,quality=read_source(args.source);started=time.monotonic()
    result=run(rows,duration,title,'',8,120,ask=ai_first.request,check=lambda:None,progress=lambda stage,done,total,device,metrics:print(f'\r{stage}: {done}/{total} · {device}                  ',end='',flush=True),warn=lambda s:print('\n'+s),quality=quality,refresh=not args.reuse_cache,roles=roles)
    ref=json.loads(args.reference.read_text(encoding='utf-8')) if args.reference else None
    report=evaluate(result,ref);report.update(models=roles,elapsed_seconds=round(time.monotonic()-started,2),source_seconds=duration)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('\nSaved',args.out)

if __name__=='__main__':main()
