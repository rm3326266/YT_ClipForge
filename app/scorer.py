from __future__ import annotations

import math
import re
from typing import Iterable
import numpy as np

from app.config import CONTENT_PROFILES
from app.models import ClipCandidate, WordTiming

HOOK_PATTERNS = re.compile(
    r"\b(wait|secret|truth|never|always|why|how|mistake|crazy|insane|literally|"
    r"actually|nobody|everyone|watch|listen|bro|stop|realize|biggest|worst|best|"
    r"million|thousand|illegal|exposed|shocking|funny|hilarious|unbelievable|kya|kyun|kaise|sach|galti|raaz)\b|क्या|क्यों|कैसे|सच|गलती|राज़",
    re.IGNORECASE,
)


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if arr.size == 0 or window <= 1:
        return arr.copy()
    w = min(window, arr.size)
    kernel = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(arr, kernel, mode="same")


def _snap_to_caption_boundary(
    target_t: float,
    captions: list[dict],
    search_radius: float = 4.0,
    prefer_start: bool = True,
) -> float:
    if not captions:
        return target_t
    best_t = target_t
    best_dist = search_radius
    for seg in captions:
        edge = float(seg["start"] if prefer_start else seg["end"])
        d = abs(edge - target_t)
        if d < best_dist:
            best_dist = d
            best_t = edge
    return best_t


def _build_hook_curve(captions: list[dict], n_bins: int) -> np.ndarray:
    curve = np.zeros(n_bins, dtype=np.float32)
    if not captions:
        return curve
    for seg in captions:
        s = max(0, min(n_bins - 1, int(math.floor(seg["start"]))))
        e = max(s + 1, min(n_bins, int(math.ceil(seg["end"]))))
        txt = seg.get("text", "")
        score = 0.15
        if "?" in txt or "!" in txt:
            score += 0.30
        matches = len(HOOK_PATTERNS.findall(txt))
        score += min(0.45, matches * 0.18)
        if re.search(r"\[(laughter|applause|cheering)\]", txt, re.I):
            score += 0.35
        curve[s:e] = np.maximum(curve[s:e], min(1.0, score))
    return curve


def build_title_and_hook(transcript: str, video_title: str, idx: int) -> tuple[str, str]:
    clean = re.sub(r"\s+", " ", transcript).strip()
    if not clean:
        return f"Viral Moment #{idx} - {video_title[:42]}", ""

    sentences = re.split(r"(?<=[.!?])\s+", clean)
    first = sentences[0] if sentences else clean
    words = first.split()
    hook_words = words[:9]
    hook = " ".join(hook_words).upper().strip(".,!?")
    if len(words) > 9:
        hook += "..."
    title = " ".join(words[:12]).strip()
    if len(title) < 12 and len(sentences) > 1:
        title = f"{title} {sentences[1]}".strip()[:72]
    return title[:75], (hook[:48] or "")


def generate_candidate_clips(
    duration: float,
    video_title: str,
    heatmap: list[tuple[float, float, float]],
    energy_curve: list[float],
    captions: list[dict],
    content_type: str = "auto",
    max_clips: int = 10,
    min_duration: float = 18.0,
    max_duration: float = 56.0,
) -> list[ClipCandidate]:
    """Score timeline using heatmap + audio energy + caption hooks and pick peaks."""
    if duration < 2.0:
        return []

    profile = CONTENT_PROFILES.get(content_type, CONTENT_PROFILES["auto"])
    min_dur = min(min_duration, duration)
    max_dur = max(min_dur, min(max_duration, duration))
    target_dur = min(max_dur, max(min_dur, float(profile["target_dur"])))

    n_bins = max(1, int(math.ceil(duration)))
    heat_arr = np.zeros(n_bins, dtype=np.float32)
    has_heatmap = len(heatmap) > 0
    for s, e, v in heatmap:
        si = max(0, min(n_bins - 1, int(math.floor(s))))
        ei = max(si + 1, min(n_bins, int(math.ceil(e))))
        heat_arr[si:ei] = np.maximum(heat_arr[si:ei], float(v))

    energy_arr = np.zeros(n_bins, dtype=np.float32)
    if energy_curve:
        take = min(n_bins, len(energy_curve))
        energy_arr[:take] = np.array(energy_curve[:take], dtype=np.float32)

    hook_arr = _build_hook_curve(captions, n_bins)

    # Dynamic weights if heatmap is missing on newer/unlisted videos
    w_heat = float(profile["heatmap_weight"]) if has_heatmap else 0.0
    w_energy = float(profile["energy_weight"]) + (0.35 if not has_heatmap else 0.0)
    w_hook = float(profile["hook_weight"]) + (0.20 if not has_heatmap else 0.0)
    w_sum = max(w_heat + w_energy + w_hook, 1e-6)
    w_heat, w_energy, w_hook = w_heat / w_sum, w_energy / w_sum, w_hook / w_sum

    combined = w_heat * heat_arr + w_energy * energy_arr + w_hook * hook_arr
    # Smooth over a ~14s window to find sustained interesting segments
    smooth = _moving_average(combined, window=14)

    # Suppress very first 3s intro noise unless short video
    if n_bins > 30:
        smooth[:3] *= 0.5

    # Greedy peak selection with non-maximum suppression
    order = np.argsort(-smooth)
    selected_centers: list[float] = []
    min_center_gap = max(8.0, target_dur * 0.65)

    for idx_bin in order:
        center = float(idx_bin) + 0.5
        if any(abs(center - c) < min_center_gap for c in selected_centers):
            continue
        selected_centers.append(center)
        if len(selected_centers) >= max_clips * 2:
            break

    # If video is short and few peaks found, cover evenly
    if not selected_centers:
        selected_centers = [duration / 2.0]

    selected_centers.sort()
    candidates: list[ClipCandidate] = []
    raw_scores: list[float] = []

    for i, center in enumerate(selected_centers, start=1):
        # Bias slightly before the peak so the setup/hook precedes the climax
        half_before = target_dur * 0.55
        half_after = target_dur * 0.45
        start = max(0.0, center - half_before)
        end = min(duration, start + target_dur)
        if end - start < min_dur:
            start = max(0.0, end - min_dur)

        start = _snap_to_caption_boundary(start, captions, search_radius=3.5, prefer_start=True)
        end = _snap_to_caption_boundary(end, captions, search_radius=3.5, prefer_start=False)
        if end - start < min_dur:
            end = min(duration, start + min_dur)
        if end - start > max_dur:
            end = start + max_dur
        start = round(max(0.0, start), 2)
        end = round(min(duration, end), 2)
        if end - start < min_dur - 0.1:
            continue

        si = max(0, min(n_bins - 1, int(start)))
        ei = max(si + 1, min(n_bins, int(math.ceil(end))))
        h_val = float(np.max(heat_arr[si:ei])) if has_heatmap else 0.0
        e_val = float(np.percentile(energy_arr[si:ei], 85))
        k_val = float(np.mean(hook_arr[si:ei]))
        raw = float(np.mean(smooth[si:ei]) * 0.5 + np.max(smooth[si:ei]) * 0.5)
        raw_scores.append(raw)

        signals: list[str] = []
        if has_heatmap and h_val >= 0.50:
            signals.append("Most Replayed Peak")
        if e_val >= 0.55:
            signals.append("High Energy / Reaction")
        if k_val >= 0.35:
            signals.append("Strong Hook")
        if not signals:
            signals.append("Engagement Spike")

        cap_words: list[WordTiming] = []
        cap_texts: list[str] = []
        for c in captions:
            if c["end"] > start and c["start"] < end:
                cap_texts.append(c["text"])
                for w in c.get("words") or []:
                    if w["end"] >= start and w["start"] <= end:
                        cap_words.append(
                            WordTiming(
                                word=w["word"],
                                start=float(w["start"]),
                                end=float(w["end"]),
                            )
                        )
        preview_txt = " ".join(cap_texts).strip()
        title_idea, hook_text = build_title_and_hook(preview_txt, video_title, i)

        candidates.append(
            ClipCandidate(
                id=f"clip_{i:02d}",
                index=i,
                start=start,
                end=end,
                duration=round(end - start, 2),
                score=75,
                heatmap_score=round(h_val, 3),
                energy_score=round(e_val, 3),
                hook_score=round(k_val, 3),
                signals=signals,
                title_idea=title_idea,
                hook_text=hook_text,
                transcript_preview=preview_txt[:360],
                words=cap_words,
            )
        )

    # Absolute heuristic (not a probability); no forced high scores.
    for cand, raw in zip(candidates, raw_scores):
        ad = bool(re.search(r'\b(sponsored by|promo code|use my code|link in the description|subscribe to)\b', cand.transcript_preview, re.I))
        cand.score = int(round(100 * max(0.0, min(1.0, raw - (0.25 if ad else 0)))))
        if ad: cand.signals.append('Possible promotion')
    candidates.sort(key=lambda c: c.score, reverse=True)
    unique = []
    for cand in candidates:
        if any(max(0,min(cand.end,c.end)-max(cand.start,c.start))/min(cand.duration,c.duration)>0.25 for c in unique):
            continue
        unique.append(cand)
        if len(unique)>=max_clips: break
    candidates=unique
    for rank, cand in enumerate(candidates,1): cand.index=rank

    return candidates


def refine_clip_with_words(
    clip: ClipCandidate,
    transcript: str,
    words: list[WordTiming],
    video_title: str,
) -> ClipCandidate:
    """Attach Whisper word timings and polish title/hook text."""
    clip.words = words
    if transcript:
        clip.transcript_preview = transcript[:420]
        title_idea, hook_text = build_title_and_hook(transcript, video_title, clip.index)
        clip.title_idea = title_idea
        clip.hook_text = hook_text
    return clip
