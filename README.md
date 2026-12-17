# YT ClipForge

**Local AI-assisted video clipping and automated Shorts editing studio.**

ClipForge analyzes long-form videos, ranks promising moments, lets you approve clips in batches, and renders captioned vertical MP4s. Built with Python, FastAPI, vanilla JavaScript, Faster-Whisper, OpenCV and FFmpeg.

**Version:** 4.4.0 · Windows-first · Local desktop application

## Features

- Local video import and authorized YouTube source retrieval, with live transfer statistics.
- Transcript-first AI analysis: full timestamped speech recognition, automatic content classification, topic mapping, story discovery and ranking. No heatmap/audio-energy scoring in new Studio projects.
- Batch clip selection, previews, timestamp editing, titles and editable per-clip captions.
- 9:16 smart crop, blurred background or split-screen layouts; word-level captions, color presets and audio normalization.
- 720p/1080p exports, individual downloads and batch ZIP export.
- CUDA Whisper inference where available; verified NVIDIA NVENC, Intel Quick Sync and CPU encoder selection with fallback.
- Persistent bottom progress dock, stage-specific throughput and ETA where measurable, cancellation and automatic control locking. Video players are preserved across active render polls.

## 4.4.0 — Modular AI Intelligence Engine

- Four task-specific text workers, three default model weights: content cleaner (`qwen3.5:0.8b`), summarizer and chapter mapper (`qwen3:1.7b`), and editor (`qwen3:4b-instruct-2507-q4_K_M`). Each role has a dedicated prompt, JSON schema and independent cached responses. Optional `qwen3.5:4b` is retained for uncovered-chapter retries or explicit worker assignments. No models are deleted.
- First launch detects these exact local tags and requests consent for each missing model. Defaults are always required by setup; other assignments use already-installed supported tags. Approximate new model payload: 5.1–5.2 GB before layer reuse. Actual VRAM and download sizes differ. Update Ollama if it does not support a model.
- Ads/filler are marked, never cut from source media or erased from the original transcript. The chapter mapper gets the source text and the summary. Confirmed ad exclusions cannot be crossed by editor ranges; uncertain ad bridges are flagged or checked separately. Original IDs and timestamps remain authoritative.
- The editor returns complete contiguous narrative ranges with concise reasons, confidence and a standalone assessment. No mandatory separate LLM review for every candidate. Python validates ranges, duration and exclusions, suppresses near-duplicates and same-kind contained alternatives, and flags weak or ASR-uncertain selections. Uncovered chapters get a bounded second attempt, not a forced clip. Model assessments are not verified quality guarantees.
- Sequentially release supported Ollama models between worker roles; keep the summary/topic weights resident across those passes when shared. Do not unload unrelated Ollama models. GPU placement remains Ollama-managed; the app reports allocation, actual generated token rate and batch metrics when available.
- Developer → AI worker assignments changes the four roles; save preferences before starting another project. **Reuse worker cache** creates a new project on the saved transcript using valid unchanged requests (keys include model tag/digest, prompt, schema and inputs). **Retry AI analysis** recomputes AI only. **Fresh transcription + AI analysis** bypasses both caches. Completed worker results and provisional clips are checkpointed; cancelled partial clips require manual review.
- Diagnostics include worker identities, timing, token counts, cache hits, exclusions and story coverage. Run `benchmark_workers.py` on a diagnostic TXT or transcript JSON to compare installed models with the same input, without downloading or transcribing the video. No live model benchmark has been run in the development environment.

## 4.3.5 — Startup readiness hotfix

Startup checks a lightweight `/api/health` endpoint instead of running encoder benchmarks. The launcher allows 90 seconds for startup and reports backend failures to the console. Use `launch.bat --web --startup-timeout 180` for diagnosis if a large database needs longer. No database schema or dependency changes.

## 4.3.4 — Shared source cache and project maintenance

- Automatically look up authorized YouTube imports by their canonical 11-character video ID before any downloader request. The SQLite v2 migration indexes existing project sources; matching links share the same existing file. Prefer the highest cached download resolution setting at or below the selected cap. Missing or size/mtime-changed files are ignored. The cache does not validate the full encoded media or bypass remote access restrictions.
- Add **Fresh transcription + AI analysis** for a saved source and a fresh-transcription checkbox for imports. Fresh mode bypasses both first-pass and recovery ASR caches plus the AI response cache. **Retry AI analysis (reuse transcript)** remains a separate action. Both create independent projects and retain original edits/exports. Library reanalysis uses fresh transcription.
- Add **Delete project** in Projects & Video Library. Confirm before deleting the SQLite project, associated clip records, and project transcript. Busy jobs cannot be deleted. Tombstones prevent legacy JSON backups from resurrecting deleted projects. Shared source videos, exported files, ASR/model caches and legacy backups are intentionally retained; this is not secure erasure.
- Developer → Python module versions displays installed distribution versions, requirements, optional components and error-related repair suggestions. Check online versions on demand. A relevant downloader/module error logs the installed version or missing status and offers a repair path. HTTP 403 alone does not prove a version problem; HTTP 429 must not be automatically retried.
- Targeted package replacement requires confirmation and the app's virtual environment. Update/reinstall yt-dlp; repair supported ASR packages at the pinned/installed compatible version. No standalone uninstall, no blanket upgrade of transitive dependencies, no automatic model-weight deletion. Run pip check after replacement, show sanitized live logs, require restart. CUDA/PyTorch repair stays in the existing dedicated setup/GPU flow. Missing unpinned packages without a verified version use setup.bat. Package metadata is not proof of healthy imports. Actual transfers/repairs depend on the configured package index and local Windows environment.
- No change to Qwen3.5 selection or story intelligence. Retain `.venv`, `data`, `exports` and model caches. Back up the database before the schema upgrade; old application versions cannot open schema v2. Existing source paths must remain accessible. `packaging>=23` is explicitly declared (normally already installed via AI dependencies).

## Historical: v4.3.3 — Qwen3.5 and analysis reliability

- Qwen3.5 4B (`qwen3.5:4b`) is the required local analysis model. An older Qwen2.5 tag no longer satisfies setup. Existing model files are not deleted. Update Ollama if it cannot load the new tag. Approve the missing model download in first-launch setup, or run `ollama pull qwen3.5:4b` yourself.
- Pass actual JSON schemas to Ollama for profile, topic, proposal and review outputs. Disable thinking for Qwen3.5 structured generation; retry malformed/truncated output with lower temperature, larger output allowance and concise instructions. Do not reuse malformed, empty, out-of-range or all-zero review responses as successful cache hits.
- Select complete semantic chapters, expand short fragments within their chapter, and retry uncovered eligible chapters individually. Ask the model to isolate sponsor pitches, discount codes and paid promotions. Recognized ad, intro and outro chapters are excluded; the topic map remains imperfect.
- Preserve valid-duration candidates with weak or all-zero semantic scores as **Needs review** instead of silently deleting them. Explicit promotional/filler exclusions still apply. Needs-review clips are excluded from the automatic Accept Top action but may be manually accepted.
- Recovery merges nearby suspicious speech regions, decodes with surrounding context, and only replaces the target region. Try installed Turbo after releasing the primary model; record sanitized failure reasons and preserve unresolved gaps. Do not assume CUDA runtime errors and model-specific allocation failures are identical. Recovery does not establish ground-truth accuracy.
- **Retry AI analysis (reuse transcript)** creates a new project with the saved transcript, source and quality metadata; it bypasses the old AI cache and does not download or retranscribe the source. Original clips, edits and exports remain intact. This action requires the original source file and a complete saved transcript.
- Download a diagnostic TXT after AI analysis, including when no clips are found or analysis fails after transcription. Reports contain the saved transcript, coverage, proposals, recovery outcomes and review results. Rendering still updates the diagnostic report with export details. Review the report for sensitive content before sharing.
- Keep `.venv`, `data`, `exports` and model caches when upgrading. No new Python dependencies are introduced. Model accuracy, actual Qwen3.5 inference, download and GPU fit still require local validation.

## Historical: v4.3.2 — Story-first intelligence

- **ASR reliability:** inspect full saved transcription for repetitive tokens/phrases, sparse text, invalid word timings and low confidence when available. Use speech detection for gaps of at least 4 seconds. Retry flagged regions with an independent decoding context; if the retry is not better, try already-installed Turbo where available. Preserve failed regions and flag them; do not automatically download models. Existing first-pass ASR cache is reused; recovered slices have their own cache. Flagged text is not proof of hallucination; legitimate repetition and silence are possible.
- **Story map:** classify genre, presentation format, tone and narrative style; build bounded chronological local topic maps and reconcile adjacent summaries before discovering clips within semantic stories. For very long stories, retain overlapping bounded windows. Ads/intros/outros recognized by the map are skipped. Unmapped ranges remain eligible for analysis.
- **Candidate repair:** segment references use `SEG_0000` strings rather than numeric timestamps. Re-query invalid references and too-short/long proposals, permitting extension or semantic splitting; no fabricated timestamps. AI-first default range is 8–120 seconds, configurable in Studio → Advanced options (up to 180 seconds).
- **Independent quality review:** separate model call grades hook, context, completeness, payoff and value; transcript reliability is computed locally. The weighted rubric and caps are experimental, not calibrated probabilities. Low-quality candidates can be rejected; unavailable reviews remain low-confidence. A missing-context suggestion can be validated and re-reviewed once. Near-identical ranges are deduplicated while distinct nested clips are retained. No fixed total clip quota.
- **Optional local vision:** in Studio → Advanced options enter the exact tag of an already-installed Ollama vision-capable local model; leave blank to disable. It samples three source frames per provisional candidate, caches visible observations and releases the vision model before text review. It cannot discover visual-only clips outside the transcript proposals or replace ASR. Cloud tags and models without vision capability are skipped; no automatic pulls. A separate vision model may be too large for your GPU.
- **Diagnostics:** post-render TXT includes flagged/recovered/unverified ranges, profile, raw tagged references, repair outcomes, independent review scores, visual notes, and final candidate data. Review details are visible on clip cards. Old projects stay unchanged; use Recent/Library source reuse to run the new pipeline on the same video.
- No new mandatory dependencies, model requirements, database schema or export workflow changes. Keep `.venv`, `data`, `exports` and local model caches. Reanalysis takes longer than 4.2.8 because it includes recovery and additional model calls. Actual ASR/LLM/vision accuracy is not yet benchmarked on the source video. See `TEST_RESULTS.txt` for exact checks and limitations.

## Historical: v4.2.8 — Post-render diagnostic report

- Automatically write `exports/<project-id>/clipforge_diagnostic_report.txt` at the end of each render batch, including partial, failed or cancelled batches.
- Studio → Finalize accepted clips → **Download Diagnostic Report (.txt)** after rendering, or use **Open Exports Folder** to locate the file directly. The report is a snapshot of the latest attempt and includes all currently available completed exports. The next render replaces it. It is deliberately separate from the Shorts ZIP because it includes the original full transcript.
- Capture the complete saved source transcript, timestamped rendered excerpts, exact FFmpeg seek/duration arguments (including edge-silence trimming), final ASS subtitle events, model identity, topic map, raw AI proposals, original and edited candidate ranges, statuses, scores, and errors. New analysis captures pre-edit data; old projects report unavailable historical fields rather than guessing. Boundary text is approximate when word timings are unavailable. No extra ASR/AI inference or package installation is needed.
- Report generation errors do not invalidate successful video exports. Known credential patterns and environment secrets are redacted; review the report before uploading because spoken or free-text data can still contain sensitive information.
- Keep `.venv`, `data`, `exports` and model caches; no SQLite schema migration or discovery/scoring changes.

## Historical: v4.2.7 — Model manager simplification

- First launch now requires Hinglish Apex, Ollama and Qwen2.5 3B only. Checks skip already installed components; each missing download still requires confirmation.
- Apex is the default model. Large-v3 Turbo and Community-1 are optional Developer downloads. Standard Large-v3 is retired; its cached weights are left untouched. Saved legacy Large-v3 preferences migrate to Apex; explicit Turbo preferences remain usable when Turbo is installed.
- Community-1 is not required for clip discovery or rendering. `setup.bat` still installs its dependencies in the main virtual environment, and the optional weights are downloaded separately. Run setup if the runtime is missing; use speaker CUDA diagnostics in the hardware panel.
- The model manager shows contextual Download, Preload, Unload and Verify cache controls. Global refresh is read-only. Verify uses provider metadata and checksums where available; no model payload is requested. A damaged-file repair estimate appears before user confirmation. Repair requests only damaged/missing files; healthy caches trigger no download. Qwen repair uses local layer checksums where the Ollama model store is accessible, quarantines confirmed corrupt blobs before pulling replacement layers, and preserves healthy layers.
- Keep `.venv`, `data`, `exports` and all existing model caches. No new package requirements or database schema changes. The older release notes below are historical; their model choices and setup steps are superseded.

## Historical: v4.2.6 — Model cache hotfix

- Recognize complete local Faster-Whisper snapshots downloaded by commit hash even if the default branch reference is missing. Keep offline inference and existing model files.
- Reject incomplete snapshots and incorrect downloaded file sizes. Retry normal Download rather than Repair to reuse cached files.

## New in v4.2.5 — Roman Hinglish captions

- **Hinglish Apex** is an optional Faster-Whisper model, using the Apache-2.0 CTranslate2 conversion `abhayhadez/anchor-hinglish-apex-ct2` of Oriserve's `Whisper-Hindi2Hinglish-Apex`. It is designed for Roman-script Hindi and mixed Hindi-English speech; use the upstream English decoder tag with `task=transcribe` (not translation). Existing Large-v3 and Turbo remain available for predominantly English sources. Download Apex once in Developer, then select it in Studio or save it as the default in Developer. This does not add a mandatory first-launch download or change saved model preferences.
- Every candidate offers **Edit captions**: preview the source, type or change timed lines, remove a single line, add a new line, remove all captions, or restore automatic captions. Changes are saved separately from source transcript data; trim changes intersect saved cues with the new clip range. Render again after changes. Manual lines use authored timestamps rather than invented word timings.
- Automatic captions are normalized to Roman letters at export; older Hindi transcripts use a lightweight approximate transliteration fallback, not a new speech-recognition pass. Unsupported scripts are excluded from caption text; the model cannot guarantee language restriction or perfect recognition. The original transcript is preserved. To use Apex on an old project, reanalyze its source using Apex or manually edit captions; existing projects are not silently retranscribed.
- Remove top hook banner from UI and renderer (even when legacy clients request it). Clean Bold is now the default caption style; animated highlighting remains available. Caption chunk boundaries respect sentence endings and prevent simultaneous overlapping caption lines.
- No new Python dependencies or database schema changes. Keep `.venv`, `data`, `exports` and existing model caches. Optional model download is authenticated and uses the existing transfer telemetry/resume controls. Model accuracy, native RTX inference and live Apex download have not been measured in this release.

## New in v4.1.5 — Data-aware setup and responsive UI

- Startup verifies local components, estimates missing payload sizes and waits for explicit approval for **each** next component (Turbo → Ollama runtime → Qwen → Community-1). Cached components are skipped. There is no auto-start of a second download.
- Each active transfer shows available/total/remaining bytes, observed transferred payload, average speed, elapsed time, ETA and file/layer progress when reported. Overall setup shows verified components and estimated remaining data. Partial caches and provider metadata can make estimates conservative. These are model payload figures, not ISP billing totals; WinGet/pip installer bytes and unsupported counters are unknown.
- Cancel requests a cooperative checkpoint, preserves cached files and returns to the setup screen. Resume starts the same missing component using provider-native partial caches. The provider may repeat an uncommitted chunk/layer; a stalled worker is stopped after a grace period. Package installers cannot safely pause mid-transaction.
- Setup scrolls vertically at small viewport sizes; controls wrap instead of clipping. Ctrl+Plus / Ctrl+Minus zoom by 10% (50–200%), Ctrl+0 resets. Preference is stored in the WebView/browser local storage and applies to setup, Studio, Developer and logs. Actual Windows DPI behavior remains to be verified.
- Optional Large-v3 in Developer uses the same transfer reporting. No new required packages or database schema changes.

## New in v4.1.4 — Authenticated Hugging Face downloads

A single optional read token in first-launch setup is used for both Turbo and Community-1. Developer provides an optional token for Large-v3 downloads and cache repair. Tokens are passed only to the download subprocess environment and are not saved by ClipForge. Authentication raises Hub rate limits but cannot guarantee faster transfers. Existing Hugging Face login is supported.

## New in v4.1.3 — Required-model startup setup

- First launch checks the local Faster-Whisper Large-v3 Turbo cache, Ollama runtime/service, Qwen2.5 3B tag, and Community-1 weights/runtime. If all are present, Studio opens without downloading anything.
- Otherwise a dedicated setup screen requests confirmation for each missing component (v4.1.5). The order is Turbo, Ollama, Qwen, Community-1. Completed assets are reused on retry or restart. The same checks run on subsequent launches, so a missing model can be restored.
- Community-1 is gated: accept the model terms and supply a read token only if authentication is required. Existing complete weights need no token. Tokens are not persisted by ClipForge.
- Large-v3 is the only model weight download exposed in Developer. Preload/unload, runtime maintenance and hardware controls remain. The default is Large-v3 when installed; Studio selects Turbo when Large-v3 is absent, so a fresh setup is immediately usable.
- Keep `.venv`, `data`, `exports`, the Hugging Face cache, and Ollama storage. Run `setup.bat` for missing Python dependencies, not for routine launch. WinGet installation is Windows-only. Local presence checks do not guarantee GPU inference or cryptographic integrity.

## Historical: v4.1.2 — Streamlined transcription and progress lifecycle

- Faster-Whisper is the only transcription engine. Only Large-v3 (default, maximum quality) and Large-v3 Turbo (faster) are selectable in Studio and Developer. Download the chosen model once in Developer; then choose the model for a new project in the import card before starting download/import. Model selection is locked while a job is active.
- Legacy saved model preferences migrate to Large-v3 (the old `turbo` alias maps to Large-v3 Turbo). Other preferences and old projects remain intact. The old cached weights are not deleted automatically. Old projects can retain their existing transcript and caption data; on-demand new transcription uses a supported model.
- Full transcription uses beam size 5 and existing word timestamps/VAD. CUDA uses INT8/FP16; VRAM estimates are advisory and actual model allocation is attempted. Large models may not fit every GPU. Model downloads remain separate explicit operations, and the Turbo download uses its correct upstream model repository.
- Transcript Editor & Video Search UI and public editing/search endpoints are removed. Timestamp trimming, internal transcript storage, AI topic analysis, subtitles and optional speaker processing are retained.
- Completed, skipped or failed speaker progress is hidden. Completion notices are compact; active downloads, analysis, speaker tasks and rendering retain live progress. Historical job results and logs remain available.
- No new Python dependencies or database migrations. Keep the existing environment, data and exports; download Large-v3 or Turbo if not already cached. Older models are no longer accepted by the new analysis and model-manager APIs.

## New in v4.1.1 — Unified dependency setup

- Close ClipForge, then run `setup.bat` once after upgrading. Community-1 uses the same `.venv` as Whisper; no nested speaker environment is created. NVIDIA detection selects CUDA 12.8 PyTorch; `setup.bat --gpu` explicitly requests CUDA and also installs Whisper CUDA packages.
- Setup verifies installed Torch, torchaudio, pyannote and package consistency. Healthy dependencies are reused. Run `setup.bat --repair-speaker` only if repair is needed (can combine with `--gpu`). Use `launch.bat` for normal startup.
- Keep existing `data/models` weights; neither setup nor normal launch downloads them. Hugging Face authorization is still required for a first download. The previous `speaker-env` is left intact but is not used by the new runtime.
- Pyannote still runs in a separate child process, now using the main interpreter. Sharing the environment removes dependency isolation; actual package/DLL compatibility must be verified on Windows.

## New in v4.1.0 — AI-first architecture and Studio redesign

- New Studio projects always transcribe the entire audio track using installed Faster-Whisper; there is no transcription toggle, Fast mode, manual category, or clip count dropdown. Qwen receives timestamped text, not video frames or audio.
- Qwen classifies content from representative transcript samples, maps topics in overlapping windows, then discovers standalone stories and ranks candidates. Validated original segment IDs are the only source of clip timestamps. Related overlapping versions may merge; overlapping duplicates are removed. No target clip count. Default duration remains 18–56 seconds (legacy API settings remain supported).
- Each successful AI response is cached locally in `data/ai-first-cache`; failed requests retry once and successful candidates are retained. Reuse the same source from the Video Library to retry. Smaller batches are used on slow measured classifier inference. AI-first does not silently substitute heuristic results. If all discovery fails, check the logs and local model runtime.
- Two header strips, a dedicated import card, step-based processing view, topic map, candidate review, finalize action, contextual export settings and compact progress dock with GPU/RAM telemetry. Optional custom prompt is in Advanced options.
- Speaker identification is optional after acceptance/finalization. Only merged accepted audio ranges plus up to one second of context at each edge are concatenated (one second silence between disjoint ranges), analyzed together, and remapped to source timestamps. This reduces input length and provides a shared label space; label accuracy is model-dependent. Editing accepted boundaries invalidates prior labels. No speaker-driven camera switching yet.
- Legacy project files/API remain compatible; no SQLite schema migration. Windows CUDA and model installation controls are unchanged. Qwen uses Ollama's GPU allocation; GPU use depends on available VRAM and runtime. AI speeds come from Ollama response statistics; exact token speed is only reported after a batch. Unknown ETA remains unknown. See [the 4.1 guide](docs/USER_GUIDE.md#41--ai-first-studio).

## New in v4.0.2 (historical) — RTX speaker processing and optional AI prompts

- CUDA-first speaker inference with Auto / Require CUDA / CPU settings; actual PyTorch device and GPU name reported. Install, repair and test PyTorch CUDA from Developer.
- Clip candidates and transcripts are saved before optional speaker analysis; skip it or retry independently without transcription. Review and edit clips while speakers run; rendering and competing jobs wait or can proceed after Skip.
- Independent stage progress, steps/sec, approximate stage-equivalent real-time speed, elapsed runtime, stage ETA and no-progress watchdog. Clustering/model loading may be indeterminate.
- Persistent speaker-result cache and optional known speaker count. Transcript segment IDs and text stay stable; labels use dominant overlapping speaker.
- Built-in default AI prompt, optional custom prompt with reset and browser-local persistence.

Existing v4.0.1 users: keep `data`, `exports` and `.venv`, then choose Developer → Community-1 → **Install PyTorch CUDA**, **Test PyTorch CUDA**, and save Speaker processing device = Auto. Previously downloaded model weights remain in place. See the user guide for limitations.

## New in v4.0.1 — Developer AI model manager

Install/start/repair Ollama via WinGet, download/refresh Qwen2.5 3B, install or repair the shared speaker runtime, download Community-1, preload and unload models from Developer. No manual environment variables needed for managed defaults. Community-1 requires one-time Hugging Face access approval and a read token; model weights are downloaded on demand; speaker dependencies are installed by setup.bat. See the user guide for platform limitations.

## New in v4.0.0 (historical) — AI intelligence

- AI discovery: opt-in local Ollama transcript analysis generates additional clip candidates directly from transcript segment IDs. IDs, length and overlap are validated; existing heuristic selection remains the fallback.
- Custom AI analysis prompt (up to 1,000 characters) steers semantic review and discovery.
- Optional local pyannote Community-1 speaker diarization labels transcript segments; no speaker names or face identity recognition.
- Historical transcript editor and search (removed in v4.1.2). Internal transcript persistence remains.
- AI discovery requests full Whisper transcription when Whisper is enabled; ordinary Fast mode is unchanged. Search is restricted to stored dialogue, not visual content. Existing SQLite projects remain compatible.

See [AI setup and usage](docs/USER_GUIDE.md#v40-ai-intelligence) for Ollama, optional speaker model setup, and limitations. AI models are not bundled. Community-1 dependencies are installed by setup.bat from v4.1.1.

## Quick start (Windows)

Prerequisites: 64-bit Python 3.12 (recommended) or 3.13, FFmpeg and FFprobe on PATH, and internet access for installation and the first Whisper model download. Use a full FFmpeg build with libass and libx264. A Devanagari-capable font is recommended for Hindi captions.

1. Clone or download this repository and open its folder.
2. Install FFmpeg from a trusted provider if needed. For example, in CMD:
   ```cmd
   winget install --id Gyan.FFmpeg -e
   ```
3. Open a new CMD window and confirm `ffmpeg -version` and `ffprobe -version` work.
4. Run `setup.bat`, then `launch.bat`. Use `launch.bat --web` for browser mode.

For an existing installation, back up the project, close the app, and copy the updated source files over the original directory. Keep `.venv/`, `data/` and `exports/` in place; stored jobs contain absolute paths. Do not move the virtual environment. For the v4.1.1 upgrade, run `setup.bat` once (or `setup.bat --gpu` for explicit CUDA), then `launch.bat` normally.

## Workflow

1. Confirm source rights and import a video or enter an authorized source URL.
2. Complete required-model setup on launch; optionally download Turbo or Community-1 in Developer and save resource preferences. In Studio, choose source quality and start AI analysis.
3. Review the topic map and accept suggested clips; adjust timestamps as needed, then click Finalize accepted clips.
4. Optionally identify speakers on accepted clips, then choose editing preset, layout, captions and resolution. Encoder preference is in Developer.
5. Render and export the approved Shorts. Monitor progress in the bottom dock.

AI scores are model judgments, not probabilities of virality. Old Fast mode is retained only in the legacy API, not in new Studio projects.

## Developer control center (3.4)

Open **Developer** to download optional Turbo or Community-1 explicitly, inspect the local cache, choose CPU worker threads, a RAM budget, the transcription device and video encoder preference, and save settings. The Studio header displays the saved configuration. The RAM budget is an advisory admission check and bounds audio chunk size, not a process-wide hard limit; FFmpeg and native libraries can use additional resources. Available RAM is checked before loading. NVIDIA VRAM estimates are advisory; actual CUDA initialization determines whether the model fits. Auto can fall back to CPU; Require NVIDIA reports an error instead.

Use **Preload / warm up** to load an installed model and execute a short synthetic inference before analyzing. Optionally enable startup preloading. Switching models releases the previous model; enabling release after jobs (default) frees resident model weights after each job. Disable that setting to keep a selected model hot across jobs. Native CUDA runtime/context allocations may persist until process exit. Model downloads are explicit child processes with cancellation and a one-hour limit; native model initialization cannot be interrupted mid-call. Model download totals may be unknown; the dock shows an indeterminate bar and Live logs show library-reported transfer output.

Use **Live logs** on either tab to open or close a bounded read-only diagnostic drawer. It displays application stage messages, selected library output, warnings, model download output and encoder diagnostics, rather than an interactive shell or complete raw console. Copy or clear the view. Logs are session-local; review before sharing. The bottom dock distinguishes cache checks, CUDA checks, VRAM checks, model loading and measured audio transcription. Unknown percentages and ETAs are not fabricated. The previous progress/refresh fixes remain in place. YouTube video download behavior is unchanged.

## GPU Dependency Manager (3.4.1)

Open **Developer → NVIDIA GPU dependencies**. Package rows show the installed version and expected DLL files in the active Python environment. **Retest CUDA & encoders** reports each DLL load result and refreshes the runtime probe. Wheel files present does not mean inference works.

**Install / repair missing GPU packages** is a user-triggered Windows-only operation. It installs the pinned missing packages and reinstalls incomplete wheels only, then runs `pip check` and rechecks CUDA. Existing complete wheels are not replaced. Live logs show pip output. Keep the app open during installation; it is not cancellable from the UI and each pip command has a 30-minute timeout. If loaded DLL files are locked, close the app and use `setup.bat --gpu` or install `requirements-gpu.txt` from CMD. Repair does not modify system drivers or NVENC. Existing venvs are reused by setup; `setup.bat --gpu` opts into GPU packages.

**Test actual CUDA inference** runs the selected installed model in a fresh process, using a synthetic ten-second audio sample with no CPU fallback and a three-minute timeout. It releases the app's resident model first, checks free VRAM, loads offline and reports pass/fail in the Developer panel and Live logs. A successful test establishes functional CUDA inference, not real speech throughput. Preload again afterward if desired. If the runtime remains unavailable after repair, restart and retest; locked native libraries may require a restart. NVENC remains a separate driver issue.

## Optional NVIDIA GPU transcription

CUDA inference and NVENC video encoding are separate. A working NVIDIA driver does not guarantee that either is available. Compatible CUDA 12, cuBLAS 12 and cuDNN 9 libraries are required for the bundled Faster-Whisper configuration. On Windows, ClipForge registers DLL paths from installed NVIDIA wheels.

For a supported NVIDIA setup, the optional runtime packages can be installed in the existing environment:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.venv\Scripts\python.exe -c "from app.transcriber import cuda_status; print(cuda_status())"
```

Verify actual inference, not just library detection:

```cmd
.venv\Scripts\python.exe -c "from app.transcriber import _get_whisper_model; import numpy as np; m,d=_get_whisper_model('large-v3'); print('Device:',d); s,i=m.transcribe(np.zeros(160000,dtype=np.float32),language='en',vad_filter=False,beam_size=1); list(s); print('Inference finished')"
```

`Device: cuda` plus successful inference confirms the synthetic test. Ensure Apex or optional Turbo is cached before running this test. Analysis never intentionally downloads model weights. CPU fallback is available. NVENC requires a functioning driver-provided encoding library; installing Python CUDA packages does not repair a missing NVENC DLL. Intel QSV is an alternative when available. See [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) for runtime requirements.

## 3.5.0 — Persistent workspace

Open **Projects & Video Library** in Studio to browse all saved projects, filter by processing status, search by project/source title, rename a project, and reopen its existing clips. The Video library lists cached source files, reports missing media, and can start a new analysis using a saved source without another download or upload. Confirm your source rights and select analysis settings before reuse. Reanalysis creates a separate project, treating the cached file as a local source; original YouTube replay heatmaps are not reused.

### Upgrade from 3.4.1

1. Close ClipForge and the publishing CLI. Back up the entire existing folder, especially `data/` and `exports/`.
2. Extract this release and copy its source files over your existing installation **at the same location**, retaining `data/`, `exports/` and `.venv/`. Old records use absolute media paths; moving them may require reimporting files.
3. Start `launch.bat` (or `python main.py --web`). SQLite is included in Python; no extra database package is needed.
4. Legacy `data/jobs/*.json` and `.transcript` files are imported automatically into `data/clipforge.sqlite3`. Original files are not removed or updated. Malformed legacy records are skipped with warnings. New changes are stored only in SQLite, so a downgrade will not see changes made in 3.5.

The database uses schema version 1, WAL journaling, foreign keys and transactions. Projects, source metadata, clips (including rendering status), and source transcripts are persisted. Media stays in the existing downloads/exports folders. Close the application before copying the database for backups, and keep the media folders with it. Run a single instance; parallel analysis/render jobs are intentionally not enabled. Settings/model cache and export metadata retain their original formats.

## Project structure

```text
app/                      FastAPI backend, analysis and editing modules
  static/                 HTML, CSS and JavaScript dashboard
tests/                    Pipeline, performance and UI regression tests
docs/USER_GUIDE.md        Detailed configuration and previous release notes
main.py                   Desktop/browser entry point
setup.bat                 Windows dependency setup
launch.bat                Windows launcher
publish.py                Optional authorized YouTube publishing CLI
requirements*.txt         Core and optional dependencies
TEST_RESULTS.txt          Recorded verification from release 4.3.2
CHANGELOG.md              Version history
```

Runtime data, exports, models and credentials are intentionally not included. The app creates its data and export directories as required.

## Testing

With FFmpeg and FFprobe installed:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Optional browser regression test:

```cmd
.venv\Scripts\python.exe -m pip install playwright
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe -m unittest discover -s tests -p test_dashboard.py -v
```

See [TEST_RESULTS.txt](TEST_RESULTS.txt) for this release’s actual verification and limitations. Real model download, physical CUDA/NVENC inference and Windows PyWebView require target-machine testing.

## Usage and limitations

Use only media you own or have permission to process, in accordance with platform terms. Editing and captioning third-party clips does not automatically establish copyright clearance or monetization eligibility. Review generated clips and metadata before publishing. No access-control bypass is implemented.

Dynamic crop is sampled face tracking, not active-speaker diarization. Most video filters are CPU-based. Download throughput and AI performance vary by hardware, content and server conditions. The app is intended for local use, not public hosting. Optional Ollama and OAuth publishing setup are described in the [detailed user guide](docs/USER_GUIDE.md).

## License

No license has been selected for this source distribution. Repository ownership and licensing decisions are reserved for the project owner. Third-party dependencies remain subject to their own licenses.
