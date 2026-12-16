from __future__ import annotations

import textwrap
from app.caption_text import roman_text
from pathlib import Path

from app.models import WordTiming


def _fmt_ass_time(seconds: float) -> str:
    cs = round(max(0,seconds)*100)
    hrs,cs=divmod(cs,360000); mins,cs=divmod(cs,6000); secs,cs=divmod(cs,100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def _chunk_words(words: list[WordTiming], max_words: int = 4, max_chars: int = 22) -> list[list[WordTiming]]:
    chunks: list[list[WordTiming]] = []
    cur: list[WordTiming] = []
    cur_len = 0
    for w in words:
        token = w.word.strip()
        if not token:
            continue
        gap = (w.start - cur[-1].end) if cur else 0.0
        if cur and (
            len(cur) >= max_words
            or cur_len + len(token) + 1 > max_chars
            or gap > 0.65
            or cur[-1].word.rstrip().endswith((".", "?", "!"))
        ):
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(w)
        cur_len += len(token) + 1
    if cur:
        chunks.append(cur)
    return chunks


def generate_ass_subtitles(
    out_ass_path: Path,
    words: list[WordTiming],
    clip_start: float,
    clip_duration: float,
    style: str = "hormozi",
    hook_text: str = "",
    show_hook_banner: bool = False,
    *, manual: bool = False,
) -> Path:
    """Create a 1080x1920 .ass file with Roman-script captions; legacy hook options are ignored."""
    # ASS colors are &HAABBGGRR&
    if style == "clean":
        font_name = "Segoe UI"
        font_size = 64
        primary = "&H00FFFFFF&"
        highlight = "&H0055E6FF&"
        outline_col = "&H00121212&"
        outline_w = 5
        margin_v = 330
        uppercase = False
        max_words = 5
    elif style == "minimal":
        font_name = "Segoe UI"
        font_size = 52
        primary = "&H00F4F4F5&"
        highlight = "&H00FFFFFF&"
        outline_col = "&H00000000&"
        outline_w = 4
        margin_v = 280
        uppercase = False
        max_words = 6
    else:  # hormozi
        font_name = "Arial Black"
        font_size = 76
        primary = "&H00FFFFFF&"
        highlight = "&H0000E5FF&"  # bright yellow
        outline_col = "&H00000000&"
        outline_w = 7
        margin_v = 360
        uppercase = True
        max_words = 3

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},{font_size},{primary},&H000000FF&,{outline_col},&H90000000&,-1,0,0,0,100,100,0,0,1,{outline_w},2,2,70,70,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []

    # Shift word timings relative to clip_start
    rel_words: list[WordTiming] = []
    for w in sorted(words,key=lambda w:w.start):
        ws = w.start - clip_start
        we = w.end - clip_start
        if we <= 0.0 or ws >= clip_duration or we<=ws or not roman_text(w.word):
            continue
        rel_words.append(
            WordTiming(
                word=roman_text(w.word),
                start=max(0.0, ws),
                end=min(clip_duration, we if manual else max(ws + 0.08, we)),
            )
        )

    if manual:
        for cue in rel_words:
            if not cue.word: continue
            # Manual lines are displayed as authored, not split into invented word timings.
            lines = "\n".join(textwrap.wrap(cue.word,width=24 if uppercase else 31,break_long_words=True))
            events.append(f"Dialogue: 1,{_fmt_ass_time(cue.start)},{_fmt_ass_time(cue.end)},Caption,,0,0,0,,{_escape_ass(lines)}")
        out_ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
        return out_ass_path
    chunks = _chunk_words(rel_words, max_words=max_words, max_chars=22 if uppercase else 30)

    for chunk_index,chunk in enumerate(chunks):
        boundary=min(clip_duration,chunks[chunk_index+1][0].start) if chunk_index+1<len(chunks) else clip_duration
        if style == "hormozi":
            # Emit one dialogue line per highlighted word in the chunk
            for i, active_w in enumerate(chunk):
                s_t = active_w.start
                e_t = chunk[i + 1].start if i + 1 < len(chunk) else active_w.end + 0.08
                e_t = min(boundary, e_t)
                if e_t-s_t<0.01: continue
                parts: list[str] = []
                for j, w in enumerate(chunk):
                    tok = _escape_ass(w.word.upper() if uppercase else w.word)
                    if j == i:
                        parts.append(f"{{\\c{highlight}\\fscx110\\fscy110}}{tok}{{\\c{primary}\\fscx100\\fscy100}}")
                    else:
                        parts.append(tok)
                line_txt = " ".join(parts)
                events.append(
                    f"Dialogue: 1,{_fmt_ass_time(s_t)},{_fmt_ass_time(e_t)},Caption,,0,0,0,,{line_txt}"
                )
        else:
            s_t = chunk[0].start
            e_t = min(boundary, max(w.end for w in chunk) + 0.12)
            if e_t-s_t<0.01: continue
            line_txt = " ".join(_escape_ass(w.word) for w in chunk)
            events.append(
                f"Dialogue: 1,{_fmt_ass_time(s_t)},{_fmt_ass_time(e_t)},Caption,,0,0,0,,{line_txt}"
            )

    out_ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass_path


def caption_draft(clip):
    """Return Roman-script, editable absolute-time cues without mutating the transcript."""
    if clip.caption_overrides is not None: return clip.caption_overrides
    words=[]
    for w in sorted(clip.words,key=lambda w:w.start):
        text=roman_text(w.word); start=max(clip.start,w.start); end=min(clip.end,w.end)
        if text and end-start>=.06: words.append(WordTiming(word=text,start=start,end=end))
    cues=[]
    for group in _chunk_words(words,max_words=4,max_chars=32):
        start=max(group[0].start,cues[-1].end if cues else clip.start)
        end=max(w.end for w in group)
        if end-start>=.06: cues.append(WordTiming(word=' '.join(w.word for w in group),start=start,end=end))
    return cues
