# Changelog

## 4.4.0 — Modular AI Intelligence Engine

- Add separate content-cleaning, summarization, semantic-chapter and clip-editor workers; use three default local Qwen tags with the old 4B model as an opt-in fallback.
- Schema-constrained responses, independent content-addressed caches, sequential supported-model unloads, per-worker diagnostics and role selection in Developer.
- Keep original transcript intact; mark promotional regions, preserve uncertain classifications and check ad continuity. Validate source IDs, reject cross-chapter/cross-ad spans and retain partial candidates on cancellation.
- Prefer complete ranges, compact editor responses and deterministic validation over a second AI review per clip. Remove same-kind contained duplicates, retry uncovered chapters, preserve low-confidence review candidates.
- Add a worker-cache reuse action and local benchmark CLI for saved diagnostic TXT / transcript JSON. No database schema migration or new Python dependencies.
- Real model quality, GPU placement and latency remain unverified; review local benchmark results before changing defaults.

## 4.3.5 — Startup readiness hotfix

- Separate readiness from hardware/model diagnostics.
- Bypass HTTP proxies for loopback health probes.
- Report startup exceptions and backend thread exits; allow configurable startup timeout.
- No database schema, model or dependency changes.

## 4.3.4 — Shared source cache and project maintenance

- Automatically look up authorized YouTube imports by their canonical 11-character video ID before any downloader request. The SQLite v2 migration indexes existing project sources; matching links share the same existing file. Prefer the highest cached download resolution setting at or below the selected cap. Missing or size/mtime-changed files are ignored. The cache does not validate the full encoded media or bypass remote access restrictions.
- Add **Fresh transcription + AI analysis** for a saved source and a fresh-transcription checkbox for imports. Fresh mode bypasses both first-pass and recovery ASR caches plus the AI response cache. **Retry AI analysis (reuse transcript)** remains a separate action. Both create independent projects and retain original edits/exports. Library reanalysis uses fresh transcription.
- Add **Delete project** in Projects & Video Library. Confirm before deleting the SQLite project, associated clip records, and project transcript. Busy jobs cannot be deleted. Tombstones prevent legacy JSON backups from resurrecting deleted projects. Shared source videos, exported files, ASR/model caches and legacy backups are intentionally retained; this is not secure erasure.
- Developer → Python module versions displays installed distribution versions, requirements, optional components and error-related repair suggestions. Check online versions on demand. A relevant downloader/module error logs the installed version or missing status and offers a repair path. HTTP 403 alone does not prove a version problem; HTTP 429 must not be automatically retried.
- Targeted package replacement requires confirmation and the app's virtual environment. Update/reinstall yt-dlp; repair supported ASR packages at the pinned/installed compatible version. No standalone uninstall, no blanket upgrade of transitive dependencies, no automatic model-weight deletion. Run pip check after replacement, show sanitized live logs, require restart. CUDA/PyTorch repair stays in the existing dedicated setup/GPU flow. Missing unpinned packages without a verified version use setup.bat. Package metadata is not proof of healthy imports. Actual transfers/repairs depend on the configured package index and local Windows environment.
- No change to Qwen3.5 selection or story intelligence. Retain `.venv`, `data`, `exports` and model caches. Back up the database before the schema upgrade; old application versions cannot open schema v2. Existing source paths must remain accessible. `packaging>=23` is explicitly declared (normally already installed via AI dependencies).

## 4.3.3 — Qwen3.5 and analysis reliability

- Qwen3.5 4B (`qwen3.5:4b`) is the required local analysis model. An older Qwen2.5 tag no longer satisfies setup. Existing model files are not deleted. Update Ollama if it cannot load the new tag. Approve the missing model download in first-launch setup, or run `ollama pull qwen3.5:4b` yourself.
- Pass actual JSON schemas to Ollama for profile, topic, proposal and review outputs. Disable thinking for Qwen3.5 structured generation; retry malformed/truncated output with lower temperature, larger output allowance and concise instructions. Do not reuse malformed, empty, out-of-range or all-zero review responses as successful cache hits.
- Select complete semantic chapters, expand short fragments within their chapter, and retry uncovered eligible chapters individually. Ask the model to isolate sponsor pitches, discount codes and paid promotions. Recognized ad, intro and outro chapters are excluded; the topic map remains imperfect.
- Preserve valid-duration candidates with weak or all-zero semantic scores as **Needs review** instead of silently deleting them. Explicit promotional/filler exclusions still apply. Needs-review clips are excluded from the automatic Accept Top action but may be manually accepted.
- Recovery merges nearby suspicious speech regions, decodes with surrounding context, and only replaces the target region. Try installed Turbo after releasing the primary model; record sanitized failure reasons and preserve unresolved gaps. Do not assume CUDA runtime errors and model-specific allocation failures are identical. Recovery does not establish ground-truth accuracy.
- **Retry AI analysis (reuse transcript)** creates a new project with the saved transcript, source and quality metadata; it bypasses the old AI cache and does not download or retranscribe the source. Original clips, edits and exports remain intact. This action requires the original source file and a complete saved transcript.
- Download a diagnostic TXT after AI analysis, including when no clips are found or analysis fails after transcription. Reports contain the saved transcript, coverage, proposals, recovery outcomes and review results. Rendering still updates the diagnostic report with export details. Review the report for sensitive content before sharing.
- Keep `.venv`, `data`, `exports` and model caches when upgrading. No new Python dependencies are introduced. Model accuracy, actual Qwen3.5 inference, download and GPU fit still require local validation.


## 4.3.2 — Story-first AI pipeline

- Add local ASR quality checks, speech-gap verification and selective alternate decoding with installed Turbo fallback.
- Reconcile natural topic/story boundaries before discovery; preserve coverage and separate recognized sponsor blocks.
- Use tagged segment identifiers, repair invalid and duration-rejected proposals, and refine missing-context boundaries.
- Add separate weighted quality review, reliability caps, near-identical-range deduplication and adjustable clip durations.
- Add opt-in local vision frame review with cache, model capability checks and unload; no implicit downloads.
- Extend diagnostic TXT and candidate review UI; update stages and version. Retain existing source, project, caption, model, and render workflows.

## 4.2.8 — Post-render diagnostic report

- Automatically save a UTF-8 diagnostic TXT beside exports and expose a download control after render completion, including partial/cancelled batches.
- Record the complete stored transcript, final rendered source excerpts, actual FFmpeg boundaries, subtitle events, raw AI proposals and pre-edit candidate snapshots.
- Include model identity, topics, candidate decisions, filenames, statuses and sanitized warnings; keep the report separate from the video ZIP.
- Maintain backward compatibility and isolate report failures from successful MP4 exports. No new dependencies or discovery algorithm changes.

## 4.2.7 — Model management

- Require Apex, Ollama and Qwen at startup; default to Apex. Make Turbo and Community-1 optional; retire standard Large-v3 without deleting caches.
- Group model controls by required/optional and display actions by installed/loaded state. Move speaker CUDA test to hardware diagnostics.
- Add read-only verification and selective repair with estimated bytes and confirmation, including Qwen blob checksum checks.
- Keep setup.bat responsible for dependencies and preserve existing project data.

## 4.2.6 — Local model cache hotfix

- Resolve complete commit-pinned Faster-Whisper snapshots without requiring a cached `main` branch reference.
- Use the configured repository for local cache discovery; retain legacy alias compatibility.
- Check file sizes against the download manifest and report missing snapshots clearly without triggering implicit network downloads.

## 4.2.5 — Roman Hinglish captions

- Optional Oriserve Apex CTranslate2 speech model for Roman Hindi / Hinglish.
- Persistent timed per-clip manual captions with add, edit, delete, clear, restore, and preview controls.
- Remove top hook banner in UI and exports; normalize automatic captions to Roman script, use Clean Bold by default, and prevent overlapping caption events.
- Preserve legacy projects, source transcripts and setup model requirements.

## 4.1.5 — Data-aware setup and responsive UI

- Explicit approval per missing component; estimated remaining data and observed payload usage before proceeding.
- Provider-driven per-model progress, bytes, speed, elapsed time, ETA and file/layer counts when available.
- Cooperative model-download cancellation and provider-cache resume, including optional Large-v3.
- Responsive scrollable setup screen, wrapped controls, global persistent Ctrl+/Ctrl−/Ctrl+0 zoom.

## 4.1.4 — Authenticated Hugging Face downloads

- Forward the first-launch read token to both Turbo and Community-1.
- Add optional masked token for Large-v3 download and repair in Developer.
- Keep credentials out of command arguments, saved settings and logs.

## 4.1.3 — First-launch model provisioning

- Add required-model setup gate with cache-aware checks, ordered downloads and retry.
- Recognize existing Ollama/Qwen and Community-1 installations; retain credentials only for the download request.
- Move required model weight downloads out of Developer; retain optional Large-v3 and runtime controls.
- Select Turbo when optional Large-v3 is absent; preserve prior settings and startup preload preference.

## 4.1.2 — Large-model transcription and active-only progress

- Faster-Whisper Large-v3 and Large-v3 Turbo only; default Large-v3, per-source override in Studio.
- Correct Turbo model repository and cache support; migrate legacy model preferences without deleting weights or resetting other preferences.
- Full transcription beam size 5; advisory CUDA VRAM estimate and actual allocation test.
- Remove transcript editor/search interface and public routes, retain internal transcripts and clip timestamp editing.
- Hide completed speaker and overall progress indicators; temporary completion notices, active-task metrics only.

## 4.1.1 — Unified Community-1 setup
- Automatically install and verify Pyannote and matched PyTorch dependencies in the main `.venv` during setup.
- Reuse healthy dependencies, preserve model weights, ignore old nested runtime markers, and retain explicit repair controls.
- `setup.bat --gpu` requests CUDA; `--repair-speaker` explicitly reinstalls speaker dependencies. Separate inference subprocess retained.

## 4.1.0 — AI-first architecture and stage-based Studio

- Mandatory full transcription; remove audio-energy and heatmap analysis from new Studio jobs. Automatic content classification, topic mapping, dynamic AI-only candidates, merging and ranking.
- Bounded overlapping batches, adaptive initial batch sizing, streaming response handling, per-batch cache and retry; retain successful candidates after partial failure.
- Contextual import, processing, review and export workspaces, compact resource/progress dock, topic map, optional custom prompt.
- Optional accepted-range-only speaker identification after review; shared clustering and timestamp remapping, stale-label invalidation.
- Existing SQLite projects, export pipeline and Developer model manager remain compatible.

## 4.0.2 — GPU speaker processing and reliability

- GPU-first Pyannote with isolated PyTorch CUDA 12.8 runtime install/repair/test and Auto/Require CUDA/CPU selection.
- Save clip results and transcript before independent speaker inference; skip or retry without losing clips or re-transcribing.
- Report actual worker stage, device, progress, throughput, runtime and stage ETA when measurable; configurable no-progress watchdog.
- Persistent speaker cache, optional speaker count, stable transcript IDs, restart recovery.
- Built-in Qwen prompt plus optional saved custom prompt and reset. No database schema change.

## 4.0.1 — Developer model manager

- Managed Qwen2.5 3B and Community-1 runtime installation, repair, download, cache refresh, preload and unload.
- Isolated CPU speaker environment and reusable worker; release-after-job applies to all managed AI models.
- Persistent managed model configuration; one-time Hugging Face authorization remains necessary.
- Existing Whisper model cache repair and hardware controls retained. No SQLite schema changes.

## 4.0.0 — AI intelligence

- Optional local transcript-driven Ollama candidate discovery and custom analysis prompts.
- Optional CPU speaker diarization via locally installed pyannote Community-1, isolated in a cancellable subprocess.
- Persistent transcript search, speaker filtering, source seeking and transcript-range clip creation/editing.
- Compatible with v3.5 SQLite storage and existing JSON migrations; no schema migration needed.
- No paid AI service required; optional model inference needs local model installation.

## 3.5.0 — Persistent project workspace
- SQLite persistence with automatic non-destructive legacy migration and interrupted-job recovery.
- Searchable project dashboard with status filters, progress, clip counts, and rename/open actions.
- Persistent cached video library with missing-file detection and new-project reuse.
- Existing analysis, editing, rendering, and developer tools remain in place.
- Added workspace API and migration regression tests.

## 3.4.1 — GPU dependency manager
- Individual NVIDIA wheel and DLL inventory, explicit targeted repair, pip dependency checks and live installation logs.
- Recursive NVIDIA DLL directory discovery and fresh diagnostics.
- Isolated CUDA-only inference smoke test with timeout; no CPU fallback.
- Reuse existing virtual environment in setup; optional `setup.bat --gpu`.
- No driver or downloader changes.

## 3.4.0 — Developer control center
- Separate Developer tab with saved CPU thread count, advisory RAM budget, Whisper device and encoder preference.
- Explicit model downloads and offline-only model cache validation before analysis.
- Automatic RAM/VRAM admission checks, optional startup preloading, warm-up and native model unloading.
- Separate cache/CUDA/VRAM/loading/transcription stages; collapsible read-only diagnostic logs.
- Preserve bottom progress dock, control locks and existing Studio editing workflow.

## 3.3.0 — Studio UI and stability
- Persistent bottom progress dock for transfers, analysis and rendering.
- Control locking and recovery during job lifecycle; non-overlapping polling and persistent video elements during rendering.
- Integrated Windows CUDA DLL registration and background subprocess window suppression.
- GitHub distribution: consolidated README, detailed historical user guide, expanded ignore rules and optional GPU dependency manifest. Application source is unchanged from the 3.3 release.

## 3.2.0 — Offline analysis performance
- Fast shortlist-only and Full transcription modes, streaming audio-energy scanning, stage progress and CUDA runtime checks.

## 3.1.0 — Source transfer
- Live transfer metrics, source resolution controls, drag-and-drop import and local upload progress.

## 3.0.0 — Rendering performance
- Working encoder probes, Intel QSV support, performance presets, 720p output and cached transcript/face processing.

## 2.0.0 — Reliability and editing
- Local media import, semantic reranking option, improved scoring, captions, sampled dynamic crop, cancellation and batch export.

For detailed release behavior and limitations, see [docs/USER_GUIDE.md](docs/USER_GUIDE.md).
