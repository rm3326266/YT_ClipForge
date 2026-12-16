from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from app.captions import generate_ass_subtitles
from app.config import EXPORTS_DIR, get_ffmpeg_exe
from app.editor import probe_video_dimensions, render_short_clip
from app.models import ClipCandidate, LayoutMode, RenderSettings, WordTiming
from app.scorer import generate_candidate_clips
from app.server import app, index, list_jobs, system_info


class PipelineTests(unittest.TestCase):
    def test_scorer_with_heatmap_and_energy(self) -> None:
        duration = 240.0
        heatmap = [
            (40.0, 50.0, 0.95),
            (130.0, 145.0, 0.88),
        ]
        energy = [0.2] * 240
        for t in range(40, 52):
            energy[t] = 0.9
        for t in range(130, 146):
            energy[t] = 0.85

        captions = [
            {"start": 35.0, "end": 42.0, "text": "Wait you will never believe this secret!"},
            {"start": 42.0, "end": 55.0, "text": "That was actually insane."},
            {"start": 125.0, "end": 140.0, "text": "Why did nobody realize this mistake?"},
        ]
        clips = generate_candidate_clips(
            duration=duration,
            video_title="Test Podcast Episode",
            heatmap=heatmap,
            energy_curve=energy,
            captions=captions,
            content_type="podcast",
            max_clips=5,
            min_duration=18.0,
            max_duration=55.0,
        )
        self.assertGreaterEqual(len(clips), 2)
        for c in clips:
            self.assertGreaterEqual(c.duration, 15.0)
            self.assertLessEqual(c.duration, 56.0)
            self.assertGreaterEqual(c.score, 0)
            self.assertLessEqual(c.score, 100)

    def test_scorer_without_heatmap(self) -> None:
        energy = [0.1] * 120
        for t in range(55, 70):
            energy[t] = 0.95
        clips = generate_candidate_clips(
            duration=120.0,
            video_title="Gaming Stream Highlights",
            heatmap=[],
            energy_curve=energy,
            captions=[],
            content_type="gaming",
            max_clips=3,
        )
        self.assertGreaterEqual(len(clips), 1)
        self.assertTrue(any(40.0 <= c.start <= 65.0 or 45.0 <= c.end <= 95.0 for c in clips))

    def test_ass_subtitle_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ass_path = Path(tmp) / "test.ass"
            words = [
                WordTiming(word="Wait", start=10.2, end=10.5),
                WordTiming(word="what", start=10.5, end=10.8),
                WordTiming(word="happened", start=10.8, end=11.3),
                WordTiming(word="next?", start=11.3, end=11.8),
            ]
            generate_ass_subtitles(
                out_ass_path=ass_path,
                words=words,
                clip_start=10.0,
                clip_duration=12.0,
                style="hormozi",
                hook_text="Wait what happened next?",
                show_hook_banner=True,
            )
            content = ass_path.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", content)
            self.assertNotIn("HookBanner", content)
            self.assertIn("WAIT", content)

    def test_render_short_clip_synthetic(self) -> None:
        ffmpeg_exe = get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sample.mp4"
            cmd = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=4:size=1280x720:rate=30",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(src),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)

            clip = ClipCandidate(
                id="test_clip",
                index=1,
                start=0.5,
                end=3.5,
                duration=3.0,
                score=92,
                hook_text="WAIT FOR THIS",
                words=[
                    WordTiming(word="Wait", start=0.7, end=1.1),
                    WordTiming(word="for", start=1.1, end=1.4),
                    WordTiming(word="this!", start=1.4, end=2.0),
                ],
            )
            for layout in (LayoutMode.blur_bg, LayoutMode.smart_crop, LayoutMode.split_cam):
                settings = RenderSettings(
                    layout=layout,
                    filter_preset="clean_vibrant",
                    burn_captions=True,
                    caption_style="hormozi",
                    show_hook_banner=True,
                    normalize_audio=True,
                    use_nvenc=True,
                )
                try:
                    out_path = render_short_clip(src, "unit_test_job", clip, settings)
                    self.assertTrue(out_path.exists())
                    self.assertGreater(out_path.stat().st_size, 10_000)
                    w, h, _ = probe_video_dimensions(out_path)
                    self.assertEqual((w, h), (1080, 1920))
                finally:
                    shutil.rmtree(EXPORTS_DIR / "unit_test_job", ignore_errors=True)

    def test_api_system_and_jobs(self) -> None:
        data = system_info()
        self.assertTrue(data["ffmpeg_ok"])
        self.assertGreaterEqual(len(data["presets"]), 4)
        jobs = list_jobs()
        self.assertIsInstance(jobs, list)
        from unittest.mock import patch
        with patch("app.server.fl.maybe_start"), patch("app.server.fl.ready", return_value=False):
            html_resp = index()
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn(b"YT ClipForge", html_resp.body)
        route_paths = {getattr(r, "path", "") for r in app.routes}
        self.assertIn("/api/jobs/analyze", route_paths)
        self.assertIn("/api/jobs/{job_id}/render", route_paths)


if __name__ == "__main__":
    unittest.main()
