"""Conservative ASR quality flags and local, bounded recovery. Never invent speech."""
from collections import Counter
import re
from pathlib import Path
import tempfile
from app import transcriber as tr
from app.intelligence import segments_for


def issues(row):
    tokens=re.findall(r'[^\W_]+',row['text'].casefold(),re.UNICODE)
    length=row['end']-row['start']; flags=[]
    if length>=5 and len(tokens)/length<.55: flags.append('very sparse text')
    if len(tokens)>=6 and Counter(tokens).most_common(1)[0][1]/len(tokens)>=.65: flags.append('repeated words')
    for n in (2,3,4):
        if len(tokens)>=n*3 and any(tokens[i:i+n]*3==tokens[i:i+n*3] for i in range(len(tokens)-n*3+1)):
            flags.append('repeated phrase'); break
    words=row.get('words') or []
    if any(w['end']<w['start'] or w['start']<row['start']-.15 or w['end']>row['end']+.15 for w in words): flags.append('invalid word timing')
    probs=[w.get('probability') for w in words if isinstance(w.get('probability'),(int,float))]
    if len(probs)>=4 and sum(probs)/len(probs)<.35: flags.append('low word confidence')
    return flags


def assess(rows):
    return [{ 'start':r['start'],'end':r['end'],'flags':issues(r)} for r in rows if issues(r)]


def speech_in_gap(path,a,b,check):
    """Silero VAD checks gaps, not loudness; absence of VAD is unknown, not silence."""
    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import get_speech_timestamps
        with tempfile.TemporaryDirectory(prefix='clipforge_vad_') as d:
            p=Path(d)/'gap.wav'; tr._extract_wav_slice(path,a,b,p,check)
            check(); speech=get_speech_timestamps(decode_audio(str(p),sampling_rate=16000))
            return sum(x['end']-x['start'] for x in speech)/16000 >= 1.0
    except Exception:
        check(); return None


def recover(path,captions,duration,model,*,check=lambda:None,progress=lambda *x:None,warn=lambda s:None,decode=None,gap_probe=None,refresh=False):
    decode=decode or tr.transcribe_clip_range; gap_probe=gap_probe or speech_in_gap
    rows=segments_for(captions,duration); original=assess(rows); work=[]; good=[]; gaps=[]; cursor=0.
    for r in rows:
        if r['start']-cursor>=4: gaps.append((cursor,r['start']))
        cursor=max(cursor,r['end'])
        if issues(r): work.append((r['start'],r['end'],r))
        else: good.append(r)
    if duration-cursor>=4: gaps.append((cursor,duration))
    # Chunk long gaps to keep VAD and ASR memory bounded.
    unknown=[]
    gap_total=sum(b-a for a,b in gaps); gap_done=0.
    for a,b in gaps:
        while a<b:
            check(); e=min(b,a+30); speech=gap_probe(path,a,e,check)
            if speech: work.append((a,e,None))
            elif speech is None: unknown.append({'start':a,'end':e})
            gap_done+=e-a;progress(gap_done,gap_total,'Checking speech gaps');a=e
    # Merge adjacent suspect targets; leave healthy rows untouched.
    groups=[]
    for a,b,old in sorted(work,key=lambda x:x[0]):
        if groups and a<=groups[-1][1]+.35 and b-groups[-1][0]<=45 and not any(r['start']<a and r['end']>groups[-1][1] for r in good):
            x,y,olds=groups[-1];groups[-1]=(x,max(y,b),olds+([old] if old else []))
        else:groups.append((a,b,[old] if old else []))
    work=groups
    total=sum(b-a for a,b,_ in work); done=0.; attempts=[]; optional=None
    if work and model!='large-v3-turbo':
        try: tr.cached_model_path('large-v3-turbo'); optional='large-v3-turbo'
        except Exception as exc:
            from app.diagnostic_report import redact
            warn('Turbo fallback unavailable: '+redact(str(exc))[:300])
    def quality(parts,a,b):
        bad=sum(r['end']-r['start'] for r in parts if issues(r)); covered=sum(r['end']-r['start'] for r in parts if not issues(r))
        return max(0,covered-bad)/(b-a)
    # Try all primary-model repairs before loading the optional model, avoiding model thrash.
    pending=[]
    def attempt(a,b,old,selected):
        check(); left=max(0,a-2.5);right=min(duration,b+2.5)
        if right-left<5:left=max(0,right-5);right=min(duration,max(right,left+5))
        info={'start':a,'end':b,'decode_start':left,'decode_end':right,'model':selected,'flags':sorted({f for r in old for f in issues(r)}) if old else ['speech in transcript gap']}
        try:
            _,words=decode(path,left,right,selected,fast=False,recovery=True,check_cancel=check,progress=lambda p,t,d:progress(done+min(b-a,(b-a)*p/max(t,.001)),total,d),**({"refresh":True} if refresh else {}))
            words=[w for w in words if a-.05<=w.start<w.end<=b+.05]
            words=[w.model_copy(update={'start':max(a,w.start),'end':min(b,w.end)}) for w in words]
            words=[w for w in words if w.start<w.end]
            parts=segments_for(tr.words_to_segments(words),duration)
            ok=bool(parts) and not assess(parts) and quality(parts,a,b)>=.50 and quality(parts,a,b)>quality(old,a,b)
            if ok: good.extend(parts)
            info['result']='recovered' if ok else 'not improved'
        except Exception as exc:
            from app.diagnostic_report import redact
            check(); ok=False; info['result']='failed: '+type(exc).__name__;info['error']=redact(str(exc))[:500]
            warn(f'{selected} recovery {a:.2f}–{b:.2f}s failed: '+info['error'])
        attempts.append(info); return ok
    if work: progress(0,total,'ASR quality recovery')
    for a,b,old in work:
        if not attempt(a,b,old,model): pending.append((a,b,old))
        done+=b-a; progress(done,total,'ASR quality recovery')
    if optional and pending:
        tr.release_models()
        total=sum(b-a for a,b,_ in pending); done=0.; unresolved=[]
        for a,b,old in pending:
            if not attempt(a,b,old,optional): unresolved.append((a,b,old))
            done+=b-a; progress(done,total,'ASR quality recovery (Turbo)')
        pending=unresolved
    for a,b,old in pending:
        if old: good.extend(old)
    final=segments_for(good,duration)
    remaining=assess(final)+[{'start':a,'end':b,'flags':['unrecovered speech gap']} for a,b,old in pending if not old]
    if remaining: warn(f'ASR quality: {len(remaining)} suspicious regions remain; candidate review will flag them.')
    if unknown: warn(f'ASR quality: {len(unknown)} gaps could not be checked with speech detection.')
    # Preserve original dict shape and order for unchanged rows; IDs are regenerated downstream.
    return [{k:v for k,v in r.items() if k!='id'} for r in final],{'initial_flags':original,'attempts':attempts,'remaining':remaining,'unverified_gaps':unknown}
