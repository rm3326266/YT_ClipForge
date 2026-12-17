"""Local, read-only diagnostics. No model calls, credentials, URLs or extra inference."""
from __future__ import annotations
from datetime import datetime, timezone
import os
import json
import re
from pathlib import Path

from app.intelligence import segments_for

REPORT_NAME = 'clipforge_diagnostic_report.txt'


def snapshot_candidate(clip):
    return dict(start=clip.start, end=clip.end, title=clip.title_idea,
                score=clip.score, semantic_score=clip.semantic_score, signals=list(clip.signals),quality_review=clip.quality_review)


def redact(text):
    """Redact known environment secrets and common credential formats, including error text."""
    for key, value in os.environ.items():
        if value and len(value) >= 4 and re.search(r'TOKEN|PASSWORD|SECRET|API_KEY|CREDENTIAL', key, re.I):
            text = text.replace(value, '[REDACTED]')
    text = re.sub(r'\bhf_[A-Za-z0-9_-]{8,}\b', '[REDACTED]', text)
    text = re.sub(r'(?i)\bBearer\s+[\w.+/=-]+', 'Bearer [REDACTED]', text)
    text = re.sub(r'(?i)(\b(?:password|passwd|token|api[_ -]?key|secret|authorization|credential)\b[\"\']?\s*[:=]\s*)(?:\"[^\"]*\"|\'[^\']*\'|[^\s,;]+)', r'\1[REDACTED]', text)
    text = re.sub(r'(?i)(https?://)[^\s/@]+:[^\s/@]+@', r'\1[REDACTED]@', text)
    return text


def stamp(seconds):
    ms = round(float(seconds)*1000)
    hours, ms = divmod(ms, 3600000)
    mins, ms = divmod(ms, 60000)
    secs, ms = divmod(ms, 1000)
    return f'{hours:02d}:{mins:02d}:{secs:02d}.{ms:03d}'


def span(start, end):
    return f'{stamp(start)} – {stamp(end)} ({start:.3f}–{end:.3f} s)'


def clipped_rows(rows, start, end):
    """Use source text for whole segments; word timing for cut boundary segments."""
    for row in rows:
        a,b=row['start'],row['end']
        if b<=start or a>=end: continue
        label=f"segment {row['id']}" + (f" · {row['speaker']}" if row.get('speaker') else '')
        if a>=start and b<=end:
            yield f"[{span(a,b)}] {label}: {row['text']}"
        else:
            words=[w for w in row.get('words') or [] if w['end']>start and w['start']<end]
            if words:
                text=' '.join(w['word'].strip() for w in words)
                yield f"[{span(max(a,start),min(b,end))}] {label} [boundary words; may be cut mid-word]: {text}"
            else:
                yield f"[{span(max(a,start),min(b,end))}] {label} [overlapping segment; exact boundary words unavailable; original {span(a,b)}]: {row['text']}"


def caption_text(ass):
    # Only remove the animation tags emitted by our renderer; retain escaped literal braces.
    ass=re.sub(r'(?<!\\)\{\\c&H[0-9A-Fa-f]+&\\fscx\d+\\fscy\d+\}', '', ass)
    return ass.replace(r'\N',' / ').replace(r'\{','{').replace(r'\}','}').replace('\\\\','\\')


def build_report(job, transcript, batch_ids, status, batch_error=None):
    rows=segments_for(transcript,job.duration)
    lines=['YT ClipForge 4.4.0 — '+('ANALYSIS DIAGNOSTIC REPORT' if status.startswith('analysis-') else 'POST-RENDER DIAGNOSTIC REPORT'),
           'Snapshot of the latest analysis or render attempt; subsequent edits are not reflected.',
           'Transcript is saved ASR output, not a new transcription of encoded audio. Times are source-relative unless specified.',
           'Do not share without reviewing transcript and personal information.', '', '1. PROJECT INFORMATION',
           f'Project ID: {job.job_id}', f'Title: {job.title}', f'Channel: {job.channel or "Unknown"}',
           f'Duration: {stamp(job.duration)} ({job.duration:.3f} s)',
           f'Generated (UTC): {datetime.now(timezone.utc).isoformat(timespec="seconds")}', '',
           '2. MODEL AND PROCESSING INFORMATION', f'Pipeline: {job.pipeline}',
           f'Fresh transcription requested: {job.fresh_transcription}',
           f'Analysis source project: {job.analysis_source_job or "Not recorded"}',
           f'YouTube source cache hit: {bool(job.transfer.get("cache_hit"))}',
           f'Transcription model: {job.whisper_model if job.use_whisper else "Disabled"}',
           f'Transcription device: {job.asr_device or "Not recorded"}',
           f'AI analysis model (editor): {job.ai_model_used or "Not recorded"}',
           f'Full transcription marked complete: {job.full_transcript_ready}',
           'Coverage: '+ (', '.join(span(a,b) for a,b in job.transcript_ranges) or 'Not recorded'),
           f'Speaker analysis: {job.speaker.get("status","Not run")}', '', '3. COMPLETE ORIGINAL VIDEO TRANSCRIPT']
    lines[-1:-1]=['ASR quality and recovery: '+json.dumps(job.transcript_quality,ensure_ascii=False),f'Optional visual model: {job.visual_model or "Disabled"}', '']
    if not job.full_transcript_ready: lines.append('WARNING: full source transcription not confirmed; all available saved segments follow.')
    if not rows: lines.append('No saved speech segments available (empty transcript or unavailable).')
    for r in rows:
        speaker=f" · {r['speaker']}" if r.get('speaker') else ''
        lines.append(f"[{span(r['start'],r['end'])}] segment {r['id']}{speaker}: {r['text']}")
    lines.extend(['','4. AI CONTENT ANALYSIS',f'Detected video type: {job.ai_category or job.content_type}',f'Failed AI batches: {job.ai_failed_batches}', 'Video profile: '+json.dumps(job.ai_profile,ensure_ascii=False),'Topics:'])
    if job.ai_profile.get('worker_models'):
        lines.extend(['Worker assignments: '+json.dumps(job.ai_profile['worker_models'],ensure_ascii=False), 'Worker execution metrics (actual recorded requests, cached calls marked):'])
        for metric in job.ai_profile.get('worker_metrics',[]):lines.append('  '+json.dumps(metric,ensure_ascii=False))
        lines.append('Excluded source ranges (segment IDs): '+json.dumps(job.ai_profile.get('excluded_ranges',[]),ensure_ascii=False))
        lines.append('Uncertain exclusions: '+json.dumps(job.ai_profile.get('uncertain_exclusions',[]),ensure_ascii=False))
    for t in job.topics:
        lines.append(f"- [{span(t['start'],t['end'])}] {t.get('title','')} | {t.get('kind','')} | {t.get('summary','')}")
    if not job.topics: lines.append('No topics recorded.')
    lines.extend(['','5. GENERATED CLIP CANDIDATES','Raw AI proposals before validation/merge (new AI-first analyses only):'])
    if job.ai_proposals is None: lines.append('Not recorded for this project/version.')
    else:
        for p in job.ai_proposals:
            lines.append(f"- Batch {p['batch']}; segment IDs {p.get('first_id')}–{p.get('last_id')}; score {p.get('score')}; {p['validation']}; ID {p.get('candidate_id','none')}")
            if 'start' in p: lines.append(f"  Source: {span(p['start'],p['end'])}")
            lines.append(f"  Title: {p.get('title','')} | Reason: {p.get('reason','')}")
            for k in ('raw_first_id','raw_last_id','origin','topic','recovery_of','quality_review','duplicate_of','boundary_refinement','context_expansion','refined_start','refined_end'):
                if k in p:lines.append(f'  {k}: '+json.dumps(p[k],ensure_ascii=False))
        if not job.ai_proposals: lines.append('No raw proposals.')
    lines.append('Story coverage: '+json.dumps(job.story_coverage,ensure_ascii=False))
    lines.append('Reused transcript from project: '+str(job.analysis_source_job or 'None'))
    lines.append('Final ranked candidates (after merge/ranking):')
    for c in job.clips:
        s=c.discovery_snapshot
        lines.append(f'\n#{c.index} | {c.id} | {c.status.value}')
        if s:
            lines.extend([f"  Original selection: {span(s['start'],s['end'])}",f"  Original title: {s['title']}",f"  Original score: {s['score']} | semantic score: {s['semantic_score']}", '  Selection signals/reason: '+ ' | '.join(s['signals'])])
        else: lines.append('  Original AI selection not recorded (older project); cannot recover pre-edit timestamps.')
        lines.extend([f'  Final selection: {span(c.start,c.end)}',f'  Final title: {c.title_idea}',f'  Score: {c.score} | semantic score: {c.semantic_score}', '  Signals: '+' | '.join(c.signals)])
        if c.quality_review:lines.append('  Quality review: '+json.dumps(c.quality_review,ensure_ascii=False))
    lines.extend(['','6. ACCEPTED AND IGNORED CLIPS'])
    for state in ('accepted','ignored','pending'):
        ids=[c.id for c in job.clips if c.status.value==state]
        lines.append(f'{state.title()} ({len(ids)}): '+(', '.join(ids) or 'none'))
    lines.extend(['','7. FINAL RENDERED CLIP TRANSCRIPTS'])
    rendered=[c for c in job.clips if c.render_status=='done' and c.export_path and Path(c.export_path).is_file()]
    for c in rendered:
        lines.extend(['',f'--- #{c.index} | {c.id} | {c.title_idea} ---',f'Export: {Path(c.export_path).name}',f'Batch: {"latest" if c.id in batch_ids else "earlier"}',f'Final selected range: {span(c.start,c.end)}'])
        details=c.render_details
        if details:
            a=details['start']; b=a+details['duration']
            lines.append(f'Actual FFmpeg source range: {span(a,b)} | requested encoded duration: {details["duration"]:.3f} s (frame/audio rounding may differ)')
        else:
            a,b=c.start,c.end
            lines.append('Actual encoder boundaries not recorded; selected range used as an estimate (older export).')
        lines.append('Spoken source transcript:')
        excerpt=list(clipped_rows(rows,a,b))
        if not excerpt and c.words:
            words=[w.word for w in c.words if w.end>a and w.start<b]
            if words: excerpt=['[Per-clip ASR fallback; source segment IDs unavailable] '+' '.join(words)]
        lines.extend(excerpt or ['No saved speech text overlaps this range.'])
        lines.append('Final burned captions (clip-relative subtitle times):')
        if details:
            lines.append(f"Mode: {details['caption_mode']} | Style: {details['caption_style']}")
            for event in details['caption_events']:
                lines.append(f"  [{event['start']} – {event['end']}] {caption_text(event['ass_text'])}")
            if not details['caption_events']: lines.append('None burned.')
        else: lines.append('Exact caption events not recorded for this export.')
    if not rendered: lines.append('No completed export files available.')
    lines.extend(['','8. RENDERING SUMMARY',f'Latest batch outcome: {status}', f'Batch targets: {", ".join(batch_ids)}',f'Completed exports available: {len(rendered)}'])
    for c in job.clips:
        if c.id in batch_ids or c.render_status=='done':
            lines.append(f'- {c.id}: {c.render_status} | encoder: {c.encoder_used or "Not recorded"} | file: {Path(c.export_path).name if c.export_path else "None"}')
            if c.render_error: lines.append('  Error: '+c.render_error)
            if c.render_status=='done' and c not in rendered: lines.append('  WARNING: export file missing.')
    if batch_error: lines.append('Batch error: '+str(batch_error))
    if job.speaker.get('error'): lines.append('Speaker warning: '+str(job.speaker['error']))
    lines.append('Processing warnings:')
    lines.extend('- '+str(w) for w in job.warnings)
    if not job.warnings: lines.append('None recorded.')
    return redact('\n'.join(lines)+'\n')
