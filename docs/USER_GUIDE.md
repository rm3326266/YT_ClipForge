# 4.4.0 — Modular workers and performance testing

1. Close ClipForge. Back up your current installation and database. Replace source files while retaining `.venv`, `data`, `exports` and your Hugging Face/Ollama caches. Launch normally. If your folders are version-named, preserve the old media paths or move the complete installation carefully; saved absolute media paths may otherwise be missing.
2. Approve each missing worker in setup. Existing model weights are preserved. Required tags: `qwen3.5:0.8b`, `qwen3:1.7b`, `qwen3:4b-instruct-2507-q4_K_M`. Optional `qwen3.5:4b` remains available. The old tag alone no longer satisfies setup. If necessary, update Ollama using its official installer.
3. Open the NOT YOUR TYPE project that has the saved transcript. Choose **Retry AI analysis (reuse transcript)** to benchmark the new architecture from the same ASR input. Or choose **Fresh transcription + AI analysis** only when you want a new ASR run. Both preserve old projects.
4. Open Developer and inspect the four worker assignments. Save after changing roles. Only installed supported local models can be assigned. Enable the optional advanced fallback if you specifically want Qwen3.5 4B to retry uncovered chapters; it may take longer. Models are loaded sequentially, but full GPU placement is not guaranteed.
5. **Reuse worker cache** reuses valid unchanged stage responses. **Retry AI analysis** bypasses all AI stage caches. The cache is separate from the full ASR cache. The original timestamps are unchanged. On cancellation, completed proposals/checkpoints remain available; provisional clips are marked for review.
6. Check the report's worker assignments, actual timings, cache status, ad ranges and story coverage. Review clips manually. Scores express editor judgment and ASR anomaly coverage, not measured accuracy or viral potential.
7. For direct comparisons, close ClipForge and run the local CLI in the project folder (with the report copied there):

```bat
.venv\Scripts\python.exe benchmark_workers.py "clipforge_diagnostic_report.txt" --out default-workers.json
.venv\Scripts\python.exe benchmark_workers.py "clipforge_diagnostic_report.txt" --editor qwen3.5:4b --out advanced-editor.json
```

Both runs use the same transcript, bypass worker caches by default, and write latency, calls, token and candidate statistics. `--reuse-cache` enables reuse; `--reference reviewed-ranges.json` optionally compares against manually reviewed start/end ranges (seconds). This is not an accuracy benchmark without human labels. No live model downloads or inference were performed in the development environment. The default editor model's GPU fit is not guaranteed.

---

# 4.3.5 — Startup readiness and source maintenance

1. Back up the current app, especially `data/clipforge.sqlite3` (close the app before copying), then replace the source files in the existing installation directory. Preserve `.venv`, `data`, `exports` and model caches. The SQLite v2 migration is automatic and old versions cannot open it. Launch using `launch.bat`.
2. Paste a previously imported authorized YouTube link (watch, short, live or youtu.be form). A valid existing cache entry is reused before yt-dlp runs. The selected quality is a cap: lower cached quality can be reused, higher cached quality will not be selected. Cache hits are recorded in logs and diagnostics. The old source file must still be at its stored path. Missing/changed files fall back to the normal import path.
3. Open a saved project: **Fresh transcription + AI analysis** reuses the source file but recomputes primary and recovery transcription and AI discovery. Choose **Retry AI analysis (reuse transcript)** to bypass ASR entirely and recompute only AI analysis. Both create independent projects. A fresh-transcription checkbox is also available for new imports. Library video analysis explicitly uses fresh ASR.
4. In Projects & Video Library → Projects, click **Delete project** and confirm. This removes saved project/clip/transcript records and the item from Recent Projects; it does not delete video library files, rendered MP4/TXT files, legacy backups, or reusable ASR/model caches. Finish/cancel active processing first. There is no in-app undo. Keep or remove exports separately in Windows Explorer as appropriate.
5. Developer → **Python module versions** lists installed versions, requirements and error hints. Click **Check online versions** for the current package index's available updates, or **Refresh installed** for a local inventory. A downloader 403 may reflect a service-side refusal, not an outdated package. Use authorized cached/local media instead of repeated requests. If needed, approve **Update / reinstall** on yt-dlp; the replacement happens via pip in the current virtual environment without a separate uninstall. Other supported packages are repaired at compatible pinned or already-installed versions. Do not close the app during installation. Restart after the attempt, check the logs and rerun analysis if appropriate. Torch/NVIDIA packages use the existing dedicated GPU/setup tools, not generic upgrades.
6. No AI discovery changes or mandatory model downloads in this release. Reuse your Qwen3.5 and Apex installations. Review the diagnostic report and local processing results before judging clip quality.

---

# 4.3.3 — Qwen3.5 and analysis recovery

1. Back up your existing folder. Close ClipForge, replace the application source, and preserve `.venv`, `data`, `exports`, and your local model caches. Launch with `launch.bat`.
2. Setup now requires `qwen3.5:4b` alongside Hinglish Apex and Ollama. If the Qwen model is missing, confirm the download. Existing Qwen2.5 files are retained. If Ollama reports an unsupported model, update Ollama and retry. The new model may be partly CPU-offloaded on a 4 GB GPU; check the reported allocation rather than assuming full GPU inference.
3. Open a prior completed or failed project with a saved full transcript and its source file. Click **Retry AI analysis (reuse transcript)** to create a new project. This reuses the current transcript and does not run speech recovery again; use a new library analysis if you want fresh ASR recovery. Your old project and exports are preserved.
4. Review the semantic chapters and candidates. The **Needs review** filter contains low-confidence or incomplete candidates; review the source before accepting. Recognized ads and filler are excluded, but misclassification is possible. Zero meaningful clips remains a valid result for unsuitable material.
5. Click **Download diagnostic report (.txt)** in the analysis toolbar even if no candidates were produced. For older projects the button generates a report from saved data. The report is a snapshot, not a new transcription. Rendering provides the separate post-render details in the latest report.
6. If Turbo recovery fails, the diagnostics now include a sanitized reason and the target/context timestamps. Check Developer model status and the live logs. No fallback model is downloaded without consent.

The guide below records historical releases and their older model/setup requirements.

# 4.3.2 — Story-first analysis

1. Back up the existing folder, close ClipForge and replace source files, preserving `.venv`, `data`, `exports` and model caches. Launch using `launch.bat`. No new mandatory model or Python package is required.
2. Reuse the original video from the library or import it again. Old projects are not silently analyzed. Select Hinglish Apex (default); optional Turbo may be downloaded through Developer if desired. Recovery tries installed Turbo only after the primary retry fails. The old full-transcript slice caches remain usable.
3. Studio → Advanced options has minimum/maximum clip duration controls (8–120 seconds by default). The algorithm is designed to produce zero or multiple worthwhile candidates per semantic story rather than a fixed quota. It may still miss or reject stories. Long content may require bounded windows and multiple calls.
4. Optional visual review: enter the exact installed local Ollama vision model tag in Advanced options. Leave blank for normal transcript-only analysis. No download occurs; vision capability is verified. Three sample frames per provisional candidate provide limited context, not continuous video comprehension. No guarantee of discovering visual-only jokes.
5. Review clip cards, including the expandable AI quality review. Scores are estimates on original AI-selected ranges, not on later manual edits. Low confidence can indicate an unrecovered transcript or unavailable evaluator. Trim, accept/ignore and edit captions as usual.
6. Finalize and render, then download the diagnostic TXT. It includes ASR flags, retry outcomes, topic map, rejected/repair proposals, review scores and exported clips. Compare with v4.2.8 using the same video, keeping source rights and private transcript content in mind.

Recovery adds processing time. Transcription coverage marks attempted processing, not verified word accuracy; flags and model scores are not guarantees. The optional vision path is an integration for an existing local model, not a bundled or automatically downloaded model. Live inference and Windows GPU performance must be verified locally.

# 4.2.8 — Post-render diagnostics

1. Import or reuse a source, analyze it, accept the clips you want, and adjust their boundaries or captions as needed.
2. Finalize and render. At the end of the batch the TXT report is written to `exports/<project-id>/clipforge_diagnostic_report.txt`.
3. Select **Download Diagnostic Report (.txt)** in the export workspace, or use **Open Exports Folder** and open the TXT there. The report is separate from the Shorts ZIP. Reopening a project retains access to its saved report; a new render replaces the snapshot.
4. Review the text before sharing. It includes the full saved transcript, AI proposals and candidate decisions, source-time excerpts, actual FFmpeg input ranges, clip-relative burned caption events, and failures/warnings. It is not a second transcription pass. Known credentials are redacted, but arbitrary sensitive speech cannot be recognized reliably.

For older projects, the original AI ranges, raw proposals and model identity may not have been saved. Those fields are marked unavailable. Reuse the source for new analysis to capture them without downloading the video again. Legacy exports without renderer metadata use the selected range as an explicitly labeled approximation. If transcript word timings are missing, overlapping boundary segments are labeled. No additional models or dependency installation are required.

# 4.2.7 — Model management

Close ClipForge and replace the source files, retaining `.venv`, `data`, `exports`, Hugging Face and Ollama caches. Launch normally. Required setup checks Apex, Ollama, Qwen, then opens Studio. It skips installed components. Standard Large-v3 is no longer selectable; old cached weights are not deleted. Apex is the default. Turbo and Community-1 can be downloaded from Developer if desired. You can render without speaker identification. The shared Python speaker dependencies remain managed by setup.bat; no model-manager dependency installation is needed.

Use the global Refresh hardware & models button to inspect the cache without a model download. For a model that might be broken, click Verify cache. Hugging Face verification fetches metadata (not weights), compares file sizes and provider hashes when available, and checks JSON configuration syntax. For gated Community-1 you may need an authorized Hugging Face token even for verification. If verification finds bad or missing files, it shows the estimated repair transfer and a separate Repair missing / damaged files button. Confirm only when ready to spend data. The repair rechecks files and requests only those needing replacement; provider-native partial caches are reused where possible. Qwen verification checks local blobs when accessible; when the service stores weights elsewhere, full verification may be unavailable. A confirmed corrupt local blob is renamed to a backup before pulling its replacement. This may temporarily affect other Ollama models sharing that already damaged layer. Use normal download resume for incomplete transfers; a force-replaced damaged file may restart on retry. No full force-redownload button is exposed.

Use Preload to warm an installed model and Unload to free its memory. Release loaded models releases all. Use the separate hardware diagnostics for CUDA tests. Existing caption editing, zoom shortcuts, sequential setup confirmations and live transfer metrics remain available.

The remainder of this guide describes historical releases. Model selection and setup instructions below are superseded by 4.2.7.

# 4.2.5 — Caption quality and manual editing

Upgrade by replacing source files while retaining `.venv`, `data`, `exports`, model caches and Ollama storage. Launch normally. In Developer → AI model manager, download **Faster-Whisper HINGLISH-APEX** using the optional Hugging Face read token; the provider conversion is available at https://huggingface.co/abhayhadez/anchor-hinglish-apex-ct2 and the original model card at https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex. The optional weights are not bundled. In Studio choose **Hinglish Apex — Hindi + English (Roman)** before analysis, or save it as your default in Developer. Pure English speech may be better served by standard Large-v3. Existing saved preferences are retained. The model is intended for Hindi/English/Hinglish, not a guarantee of recognizing only those languages. Audio accuracy and GPU throughput must be checked with representative recordings.

On any candidate card click **Edit captions**. The dialog displays grouped Roman-script lines and a source video preview. Start and end fields are in seconds relative to the clip; the server stores absolute source times. Enter or edit the caption text, preview the line, or remove it. Use **Add caption** for a new timed cue. Lines cannot overlap and must fit within the clip. Use **Save captions**, **Remove all** to suppress subtitles for this clip, or **Restore automatic** to undo manual overrides and use the original transcription. A saved override is not deleted on restart; trimming a clip clips or removes cues outside the new range. Manual edits invalidate an earlier render; render again to apply them. The global Burn captions checkbox still controls whether captions are included. The top hook banner is never rendered. Manual captions are displayed as lines with exact cue intervals, not word animation. Automatic caption highlighting remains available.

Existing Devanagari transcripts are romanized with a lightweight fallback and may need corrections. Apex produces Roman text directly but its model card describes possible recognition and spelling errors. Reuse an old video from the library and select Apex to get a new transcript with the new model, or edit the existing clip's captions manually. There is no automatic bulk re-transcription or transcript-search UI. No new mandatory dependencies.

# 4.1.5 — Data-aware first-launch setup

Keep `.venv`, `data`, `exports`, the Hugging Face cache and Ollama storage when upgrading. Launch normally. The setup wizard checks existing models before downloads and lists estimated remaining model payloads. Click the named component button to authorize exactly one installation. When it finishes, review observed data used and the next size estimate before approving the next component. You can close the wizard between components and continue on another connection later.

During a supported model transfer, **Cancel download** requests a cooperative stop at the next provider checkpoint. Wait for the paused status before closing the application. **Resume** continues the missing model without deliberately deleting partial files. Hugging Face HTTP transfers can reuse incomplete files and Ollama can reuse layers; a provider may re-fetch a chunk or layer. WinGet or pip installation is not cancellable from the wizard. Unreported byte counts/ETA are Unknown. Session payload counters reset when the application restarts and exclude protocol overhead and package installations.

Use Ctrl+Plus (or Ctrl+=), Ctrl+Minus and Ctrl+0 for UI scaling; the browser/WebView stores the zoom preference. The setup screen scrolls when it does not fit. The same byte telemetry is used for the optional Large-v3 download in Developer.

# 4.1.4 — Hugging Face authentication

Use the same Hugging Face read token for Turbo and Community-1 in first-launch setup. In Developer, enter an optional read token before downloading or repairing Large-v3. ClipForge clears the field upon submission and does not persist it. An existing Hugging Face login or HF_TOKEN environment variable can also be used. Authentication can raise rate limits but does not guarantee higher transfer speeds. Community-1 still needs repository access. Ollama and Qwen do not use Hugging Face credentials.

# 4.1.3 — First-launch model setup

On launch ClipForge checks Turbo, Ollama, Qwen2.5 3B and Community-1. If all are present it opens Studio automatically. Otherwise select Download missing models on the setup screen. Community-1 requires Hugging Face model access and a read token if the files are not already available and no Hugging Face credentials are configured. No token is needed for existing verified files. On failure, retry; completed downloads are checked and reused. After setup, Large-v3 is the only optional model download in Developer; the required models retain maintenance and preload controls. Existing projects and model caches remain unchanged. If the optional Large-v3 is not installed, Studio starts with Turbo. Subsequent sections describe historical releases.

# 4.1.2 — Model selection and progress cleanup

- In Developer, download Faster-Whisper Large-v3 (default) or Large-v3 Turbo (speed). Both use the same Faster-Whisper/CTranslate2 engine. In the Studio import card, select one before starting video download or import. Changing the model during an active job is not supported.
- The old four model options and transcript editor/search are retired. Existing cached weights are not erased. Old saved model preferences migrate without resetting other preferences. Existing project data, transcripts, subtitles and timestamp controls stay available; new speech recognition uses one of the two supported models.
- Full analysis uses beam size 5. CUDA uses INT8/FP16; VRAM estimates are not hard limits. Test actual CUDA inference in Developer. Large-v3 may exceed available VRAM; Turbo may be a better fit. Require CUDA prevents automatic CPU fallback.
- Speaker progress disappears when the task ends. A compact notification appears on completion and the accepted-clip panel retains the result summary. Only active work has progress metrics.
- Upgrade by retaining `.venv`, `data` and `exports`. No new setup installation is required if v4.1.1 works. Download the selected large model once; it is not bundled.

Earlier sections below describe historical releases; their model selection and transcript editor instructions are superseded by this section.

---

# 4.1 — AI-first Studio

**Upgrade:** close ClipForge, back up your installation, then copy the source contents over the old folder. Keep `data`, `exports`, and `.venv` in place. Start with `launch.bat`. No new mandatory Python dependencies or database schema migrations.

1. Developer: install/download your speech recognition model and Qwen2.5 3B. Keep the device preference on Auto, or require CUDA for speech recognition to avoid unintended CPU fallback. Ollama manages its own GPU offload; the progress panel reports its reported VRAM allocation. Install/Test PyTorch CUDA for optional Community-1 if needed.
2. Studio: click New project, confirm source rights, paste the URL and choose quality, or import local video. Analysis always covers the entire audio. Advanced options contains the optional custom prompt. There is no clip-count choice or manual category.
3. The full transcript is persisted before Qwen analysis. Qwen first classifies representative text samples, then maps topics and discovers clips from overlapping bounded windows. The model can return zero or many clips. IDs and duration are validated; duplicates are removed and related overlapping versions may merge. The topic map is approximate, not a guarantee of perfect global story segmentation.
4. Successful model responses are cached, with one retry per failed batch. Partial results are marked with warnings. Use the Video Library and the same model/prompt/source to retry; completed ASR slices and AI batches can be reused. If the model cannot discover clips, the AI-first pipeline does not generate unrelated heuristic candidates. Source without speech may yield no clips.
5. Review candidates, preview, adjust timestamps, and accept the ones you want. Click **Finalize accepted clips** to show export settings and optional **Identify speakers**. Back to review returns to candidate selection. Accepted clips remain editable when no speaker/render task is active.
6. Community-1 reads only accepted time ranges with short context padding and joins them into a temporary audio file with silence between disjoint ranges. It processes this one recording to share labels and remaps results to source timestamps. Labels are anonymous and not guaranteed to be consistent if voice quality is poor. Editing accepted boundaries clears old labels; rerun if desired. No automatic face identification or camera switching.
7. Render accepted clips or skip optional speaker inference. Progress includes stage, batches/audio time, elapsed, ETA when measurable, and local GPU/RAM telemetry. Ollama reports actual generated-token speed after a batch; while streaming, response-chunk counts are not token counts. A socket read can take up to 120 seconds to time out, and cancellation is checked at safe checkpoints. Actual Windows hardware, CUDA, model inference and long-source performance need target-machine testing.

Earlier sections below are historical. The legacy API still supports v4.0.2 analysis options, but new Studio projects use the AI-first pipeline.

---

# 3.4 — Developer tools

See the README Developer control center section for current instructions. Back up the existing project and copy the ZIP contents into the existing directory; keep `.venv`, `data` and `exports`. No new dependencies are needed. Open Developer, refresh the cache, download a model if missing, save preferences, then preload it if desired. Native model loading may remain busy until the runtime returns; exact percentage and immediate cancellation are not available for that native call. Explicit model downloads support cancellation. The model manager uses the existing Hugging Face cache. The Developer logs show the application and selected library messages, not a full shell. The following sections document earlier releases and are historical.

---

# YT ClipForge 3.3 — Studio UI and stability

## Upgrade (existing Windows installation)
1. Close ClipForge and its terminal. Back up the existing folder.
2. Extract the ZIP to a separate directory. Copy the **contents** of `YT_ClipForge_3_3` over your existing project, replacing source files when prompted. Keep the existing path, `.venv`, `data`, and `exports`.
3. Run `launch.bat`. No additional dependencies or environment setup are needed for this upgrade if 3.2 was working. On a fresh installation follow the setup instructions below.

## What's new
- A desktop layout with distinct source and analysis controls, review workspace, export settings and an always-visible bottom status dock. The workspace scrolls independently of progress.
- Overall job progress and current-stage detail: local upload, remote transfer, audio scanning, transcription, candidate analysis and rendering. Rendering shows current clip percentage, encoder, encoding speed and encoding-only ETA when available. Unknown values are not fabricated.
- Source inputs, project switching, clip edits, batch actions and export settings are disabled while a job or start request is active. Cancel stays available for active jobs, then locks while cancellation is pending. Completion, errors and cancellation restore relevant controls. Downloads unlock when a completed export exists.
- Polls are non-overlapping. Clip cards and video elements stay mounted during active render polling; a final refresh at completion restores export actions. Preview loading is deferred until requested. Media subprocesses use CREATE_NO_WINDOW on Windows to reduce possible console-window flashes. The Windows-specific behavior needs verification.
- Includes the earlier CUDA DLL registration patch: GPU transcription is independent of NVENC encoding. No automatic repair of missing NVIDIA driver DLLs is attempted. Working Intel QSV and CPU encoders remain available. NVIDIA runtime packages already installed in the venv are retained. The encoder probe now preserves the beginning of error messages.
- Asset query versions reduce the chance of stale WebView cache loading old UI files.

## Current verification
The new Chromium dashboard lifecycle test passed using mocked API and XHR responses (not live Windows PyWebView). Five existing performance tests passed, including real 720p renders in all three layouts. Python and JavaScript syntax checks passed. All 27 tests in the full regression suite passed, including real four-clip batch rendering, local import, simulated downloads, and the new UI lifecycle test. The download tests mock yt-dlp, so live retrieval is not verified. Physical GPU, real Whisper inference, actual YouTube transfers and Windows console/window behavior were not tested for 3.3. Prior test totals below are historical, not new 3.3 results. See TEST_RESULTS.txt.

Optional browser test: `python -m pip install playwright`, `python -m playwright install chromium`, then `python -m unittest discover -s tests -p test_dashboard.py -v`. This is not a runtime dependency.

---

# ClipForge 3.2 — Offline analysis performance

## Upgrade
Close the app, back up your existing project and copy the contents of this ZIP over it. Retain `.venv`, `data`, and `exports`. No new dependencies are required; run `launch.bat`.

## Analysis modes
- **Fast (default):** stream the audio energy curve, shortlist up to requested clips + 2 promising windows, merge overlapping ranges with 3-second padding, and transcribe only these windows using Whisper beam size 1. Word-level captions are retained. Faster but can miss quiet or otherwise unsampled interesting speech. Full-source mode remains available.
- **Full:** transcribe the full video in bounded chunks, with beam size 3. Better coverage but longer processing.
- **Local AI** is now off by default; enable it only if an Ollama model is configured and you want semantic reranking.
- The live analysis panel shows current stage, device/fallback reason, processed vs planned source time, elapsed time, throughput and estimated stage ETA when measurable. Model loading, silent audio and individual inference calls may delay updates; no exact end-to-end ETA is promised.
- Audio energy uses FFmpeg streaming CPU decode, bounded memory, cancellation and a 90-second no-data timeout. CUDA is checked through CTranslate2; Whisper attempts CUDA INT8/FP16 when available, otherwise CPU INT8 (up to 8 threads). Windows CUDA requires compatible NVIDIA drivers and CUDA 12/cuBLAS/cuDNN 9 DLLs. See https://github.com/SYSTRAN/faster-whisper for setup. NVENC and QSV are independent video encoders, not Whisper accelerators. Driver errors must be fixed separately. A GPU failure during inference triggers CPU retry when an exception is recoverable.
- Cached transcript ranges are reused on the same unchanged source path and settings; re-importing a file to a new path may not hit the cache. Fast and Full caches are separate. Adjusting timestamps outside transcribed coverage causes caption generation for the new range at render time. Cancellation is cooperative; a native Whisper inference/model-loading call may need to return first.
- YouTube downloading and local upload are unchanged. First-time model downloads require internet; subsequent inference can run locally with cached models. No claim of measured real Whisper or Windows GPU speed is made.

## Verification
26 tests passed. Synthetic 20-minute mono WAV energy scan took 0.253 seconds in the Linux test environment (not a laptop or compressed-video benchmark). A simulated 60-minute energy timeline with six requested clips planned 347 seconds of transcription instead of 3600. Real Whisper/GPU inference, Windows UI, and YouTube transfers were not tested. See TEST_RESULTS.txt.

---

# ClipForge 3.1 — Source transfer update

## Upgrade from 3.0
Close the application, back up the existing project, then copy the contents of the new ZIP over the existing project directory. Keep `.venv`, `data`, and `exports`. No new Python dependencies are needed. Run `launch.bat`.

## Source quality and download dashboard
Select a maximum source quality before extracting: 480p (data saver), 720p (default), or 1080p (detail). The source cap is independent of the vertical export resolution; exporting at 1080p does not recover detail lost in a lower-resolution source. Only authorized sources should be processed. The actual selected format and size depend on availability. The downloader does not attempt to circumvent HTTP 403/429 restrictions.

The dashboard shows transferred bytes, exact or estimated file total, remaining bytes, current transfer throughput in binary units and Mbps, per-file ETA, and cumulative bytes across observed streams. Separate audio/video streams have separate totals and ETAs; the final merged file size is shown on completion. Unknown data is shown as a dash. The measured throughput is not a full internet speed test. Server restrictions and connection performance cannot be guaranteed. The existing job ID is not reused by a new extraction; automatic cross-job download resume is not implemented.

## Local source upload
Check the source-rights box, click **Upload Local Video** or drop one file onto the window. MP4, MOV, MKV, WebM, AVI and M4V are accepted, up to 8 GiB, provided the source can be decoded. The progress panel shows browser-to-local-server transfer, not internet usage. The app copies the file into its own project storage; this consumes additional local disk space. After import, the same analysis and rendering pipeline runs. H.264 MP4 is recommended for browser previews. Some containers/codecs can be processed but may not preview in the browser. Cancel aborts the client upload; if the server already accepted it, check Recent Projects for the resulting job.

## Validation
21 regression tests passed, including synthetic FFmpeg rendering, local upload and simulated download telemetry. Live YouTube requests and Windows drag/drop behavior were not tested. See TEST_RESULTS.txt.

---

# YT ClipForge 3 — Local Viral Shorts Studio

A performance-focused upgrade of ClipForge 2, preserving FastAPI, vanilla HTML/CSS/JS, PyWebView and FFmpeg. Import your own or properly authorized media, review candidate clips, and batch-render vertical MP4s. Scores are estimates, not probabilities or guarantees of virality.

## Windows installation

1. Install **64-bit Python 3.12** (recommended) or 3.13 from python.org. Python 3.15 is not recommended because native ML dependencies may not have compatible wheels.
2. Extract this ZIP into a writable folder. Run `setup.bat` to create a virtual environment and install dependencies. Internet access is required for installation and first Whisper model download.
3. For best results install FFmpeg with `ffprobe`, `libass` (subtitles) and `libx264`, and put it on PATH. Imageio's bundled FFmpeg is a fallback; YouTube merging may need full FFmpeg/FFprobe. Install a font with Devanagari support (e.g. Noto Sans Devanagari) for Hindi captions.
4. Run `launch.bat`. To use an ordinary browser, run `launch.bat --web`. Close the terminal to stop the app. Only one instance should run at a time.

Manual setup (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --web
```

## Upgrade an existing ClipForge 2 installation (recommended)

Close ClipForge completely. Back up your existing project folder. Extract the v3 ZIP separately and copy its contents into the existing **YT_ClipForge_2** project folder, allowing source files to be replaced. This archive does not include `data`, `exports` or `.venv`, so those folders are not replaced. Keep the original project path: saved jobs store absolute paths. Do not move the old virtual environment. In CMD opened in that existing folder, run:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
launch.bat
```

If installing from scratch use setup.bat instead. The dependency file pins Faster-Whisper 1.2.1 and PyAV 18.1.1, the versions verified by the user to import successfully on their Windows machine. No Python reinstall is needed if the old environment is already working. Actual ASR still needs verification.

## Performance settings (v3)

The startup system endpoint performs real 2-second 1080x1920 synthetic encoding trials for CPU, Intel QSV and NVIDIA NVENC using balanced codec options. The dashboard shows the fastest working encoder in that trial. The first startup may take a few extra seconds; results are cached per process. Auto uses the measured order; explicit Intel/NVIDIA selections try that encoder first when it works, then fall back to other available encoders. Failed hardware encoders are remembered until restart; failures and actual chosen encoder are shown during rendering. Synthetic speeds are not quality-matched or promises of real clip speed. CPU can be selected explicitly; GPU availability is not inferred merely from a compiled encoder list.

| Preset | Default resolution | CPU encode | Face tracking | Filters |
|---|---|---|---|---|
| Fast | 720x1280 | ultrafast, CRF 25 | Off | None; audio normalization off |
| Balanced | 1080x1920 | veryfast, CRF 22 | Static | Clean vibrant; normalization on |
| Quality | 1080x1920 | fast, CRF 19 | Dynamic | Clean vibrant; normalization on |

Presets set UI defaults; individual controls can override them. Fast prioritizes speed and may produce larger files or reduced compression efficiency. All use H.264/AAC, 30 fps by default. Fast defaults to blur layout to preserve the entire source image; select smart crop with tracking off for a centered crop. Whisper model is chosen independently at analysis time (base by default). Captions remain enabled; enable a larger model if accuracy is insufficient.

Changes: a single low-resolution FFmpeg sampling pass replaces repeated random face-frame seeks; results are cached in memory per source/range. Blur is computed on a quarter-resolution background before upscaling. Fast mode skips sharpening; filter thread counts are bounded by available logical CPUs. Whisper uses CPU INT8 with bounded threads and beam size 3, and retains the previous CUDA attempt/fallback. Transcription slices are cached on disk in `data/transcripts`, keyed by source path, size, modification time, model and timestamps. Re-analysis of the same source path can reuse completed chunks; importing a new copy creates a new source path, so it may not hit this cache. Successfully completed full transcription avoids unnecessary per-clip ASR. If ASR fails during rendering, remaining per-clip retries are skipped for that batch with a warning. Restart/re-render after resolving the cause.

Rendering exposes the current stage, actual encoder, encoding speed and encoding-only ETA. Per-stage wall times are stored in job JSON. CPU/GPU filters and decoding are still CPU-based in this release; no CUDA/QSV filter chain or concurrent rendering was added, because mixed filter support and shared hardware resource contention need target-machine tests. Face tracking remains sampled and not active-speaker detection. No exact speedup is promised. Test one short authorized local source first and compare with the previous settings.

## Workflow

- Confirm source rights, then choose **Import File** for MP4 or other supported local media (MP4/H.264 recommended for browser previews), or an authorized YouTube link where downloading is permitted. Rights confirmation is not a substitute for compliance with platform terms. For your own YouTube content, prefer downloading it through the official creator tools and importing the file. No access-control bypass is implemented.
- Choose profile and clip count. Whisper transcribes the source before ranking; it can be disabled for a quick energy/caption-only pass. Model sizes trade speed for accuracy. Hindi/Hinglish support depends on the model and audio quality.
- Review suggested clips, adjust timestamps, titles and hooks, accept or ignore individually or in batches. A score is a heuristic estimate, not a probability. Quiet moments and context can still be missed.
- Choose layout, caption style, color grade, audio normalization, dynamic crop, optional subtle punch-in and edge silence trim. Render accepted clips, preview, download individually, or download a ZIP. Exports contain MP4s and `shorts_metadata.json`.
- Cancel busy jobs; rendering stops the FFmpeg child promptly, but downloads, ASR and model requests stop at their next checkpoint. Interrupted jobs are marked on startup; render again or re-import as needed. Re-render failed accepted clips by rendering the accepted set again.

## Optional semantic AI (local Ollama)

Open **Developer → AI model manager**. No PowerShell commands are needed for the supported models.

## v4.0 AI intelligence

### Discovery and custom prompts

1. In the Qwen2.5 3B row, click **Install / start runtime**. On Windows this uses WinGet (Windows App Installer) to install the official Ollama package, then starts the local service. Existing installations are detected. On other platforms only an existing Ollama installation is supported.
2. Click **Download model** (or **Refresh cache** if already downloaded). This registers Qwen2.5 3B as the default ClipForge AI model and persists that setting under `data/models`. **Preload** keeps the model in Ollama memory; **Unload** releases it. Ollama chooses CPU/GPU placement. Repair runtime reinstalls the Windows Ollama package; refreshing the cache asks Ollama to pull and verify available layers.
3. In Studio enable **AI candidate discovery** or **Local AI if configured**. A built-in default prompt is automatically used; enable Custom AI prompt only to override it. The browser stores the custom preference locally, and Reset to default clears it. Discovery uses validated segment IDs and rejects overlapping or invalid candidates. Both features are optional; failures fall back to heuristic selection. No source video or transcript is sent to an external AI provider by this integration.

### Speaker diarization (optional)

1. Close ClipForge and run `setup.bat` to install Community-1 dependencies into the main `.venv`. Healthy existing dependencies are verified and reused. Setup selects CUDA when NVIDIA is detected, otherwise CPU. `setup.bat --gpu` explicitly requests CUDA. Use `setup.bat --repair-speaker` only when repair is necessary; the Developer install/repair controls remain available but close the app and run setup if Windows reports locked files. Old nested `speaker-env` is no longer used and is not deleted. Existing weights are retained.
2. Accept the terms on the official [Community-1 model page](https://huggingface.co/pyannote/speaker-diarization-community-1). Create a Hugging Face read token with access to the model, paste it into the masked field in Developer, and click **Download model**. The token is passed to the download subprocess only; ClipForge does not persist it. If already authenticated, the field may be left blank. Use **Refresh cache** to force a fresh download of weights.
3. **Preload** starts a resident, isolated speaker worker on the selected device. It is reused during speaker analysis; **Unload** closes it. Enable **Identify speakers** in Studio. Full transcription produces the most complete labels. Inference is local, with hub access and pyannote telemetry disabled. Labels represent anonymous speakers, not identities. Long recordings may consume significant RAM/time.

### v4.0.2: Upgrade an existing CPU speaker runtime to CUDA

1. Close ClipForge and back up your existing installation. Copy the new source files over the existing source tree, keeping `data`, `exports`, `.venv`, and the existing `data/models` directory. Start with `launch.bat`.
2. In Developer → Community-1 click **Install PyTorch CUDA**. It installs matched torch/torchaudio 2.11.0 CUDA 12.8 wheels in the main `.venv` with pyannote.audio 4.2.0 (from v4.1.1). Prefer `setup.bat --gpu` while the app is closed. Shared package compatibility is checked with pip check. If installation is incomplete, use **Repair PyTorch CUDA**. Installation may require several GB of downloads and disk space; a compatible NVIDIA driver is required. No graphics driver changes are made.
3. Click **Test PyTorch CUDA**. This verifies actual tensor allocation and computation on CUDA, not full model inference. Save Speaker processing device = Auto (default), or Require NVIDIA CUDA to forbid CPU fallback. CPU-only remains an option. If Auto cannot initialize CUDA it reports CPU fallback; a CUDA worker error can also trigger a CPU retry. A no-progress timeout stops the optional task rather than retrying indefinitely.
4. Existing downloaded model weights do not need to be downloaded again. Enable Identify speakers in Studio, optionally specify known speaker count (blank = automatic). Clip results become available first. Use **Skip speakers** to stop only the optional task. Existing transcript and clips survive. Open Transcript Editor & Video Search → Identify / retry speakers to run separately later using the saved transcript. Speaker labels use dominant overlap on existing transcript segments so IDs stay stable; labels are anonymous, not identities.
5. The separate speaker panel displays actual device, segmentation/embedding step counts and progress, measured steps/sec, approximate stage-equivalent real-time throughput, total and stage elapsed time, and stage ETA where measurable. On completion the reported x-real-time speed is source duration divided by total speaker task runtime. Loading and clustering do not always expose measurable units; no invented percentages/ETAs. Default watchdog: five minutes without a changed progress event; configurable from 60 to 1800 seconds. A long legitimate silent stage can trigger this timeout. Rendering and new jobs remain serialized with speaker inference to avoid VRAM contention; clip review/editing is available during inference.
6. Completed turns are cached in `data/speaker-cache` using source path, size, modification time, model file metadata, duration and optional speaker count. Cache is enabled by default. Source changes or count changes invalidate the key. Existing model weights and existing databases remain compatible. CPU clustering and audio preparation still occur even with CUDA selected. Actual throughput must be measured on the target machine.

All supported model operations are explicit, serialized with jobs, and report stages and live logs. Download cancellation is best-effort; native loads and package installation cannot be safely cancelled. **Release loaded models** releases Whisper, the speaker worker, and the configured Ollama model; **Release model memory after jobs** applies to these integrations. Existing startup preload checkbox still refers to Whisper. Refresh hardware & models rechecks availability. Existing environment-variable overrides are retained for advanced users; they take precedence over managed defaults. If a manually configured speaker path is used, its runtime must be installed in the main environment. No model weights are bundled, and the Windows installer, real model downloads and model inference require testing on the target system.

### Search and transcript editing (historical; removed in v4.1.2)

1. Open a saved project and expand **Transcript Editor & Video Search**.
2. Enter spoken words or filter by an available speaker. Use Previous/Next for longer transcripts.
3. Seek to a result to preview the original video. Set a start segment and an end segment (can span search pages). The selected continuous interval includes any intervening speech, even when a speaker filter is active.
4. Choose Create new clip or Edit clip #N and save. The 1–180 second limit and maximum 25 clips per project still apply. Review and accept a new clip before rendering. Existing clip edits invalidate outdated exports when boundaries change.
5. Fast mode may store only selected windows; reanalyze a cached video using Full mode for broader search. Visual scene search and disjoint multi-segment editing are planned for later releases.

Existing v3.5 databases and transcript rows remain readable; speaker fields are optional. Back up `data`, `exports` and `.venv` before replacing source files. The transcript panel also works for old projects with saved transcripts without configuring AI.

## Optional publishing and metrics (CLI)

Install `requirements-publish.txt` into the same venv. Enable YouTube Data API v3 in your own Google Cloud project, configure consent, create a Desktop OAuth client, and save its credentials privately as `client_secrets.json` (never commit or share it). See https://developers.google.com/youtube/data/guides/uploading_a_video and https://developers.google.com/youtube/data/reference/rest/v3/videos/insert. Use only your own channel and authorized content. Close the app before running the CLI to avoid concurrent project writes. In 3.5, find job and clip IDs via the local `/api/jobs` endpoint or export metadata. Legacy JSON files are no longer updated.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-publish.txt
.\.venv\Scripts\python.exe publish.py upload JOB_ID CLIP_ID --privacy private --made-for-kids no
.\.venv\Scripts\python.exe publish.py metrics JOB_ID CLIP_ID
```

Choose the made-for-kids value accurately for each video. Upload requires explicit confirmation and OAuth in a browser; no automatic public posting. Optional `--publish-at` takes a future ISO-8601 timestamp with timezone and private privacy. API availability, quota and scheduling restrictions apply. No credentials are included; live uploads and metrics retrieval are unverified. Metrics can also be entered manually from the dashboard. No automatic score calibration is implemented.

## Testing

Install `requirements-test.txt`, then run `python -m unittest discover -s tests -v`. The real media tests use synthetic sources and require full FFmpeg and ffprobe on PATH. See TEST_RESULTS.txt for actual verification in the build environment. No personal videos, credentials, venv, model weights or test outputs are bundled.

## Scope and remaining limitations

- Dynamic crop is sampled dominant-face tracking, not true audio-visual active speaker diarization or multi-camera editing. Split layout duplicates two views of the same source. Subtle punch-in is a static zoom preset; advanced animated zooms, transitions, scene-aware edits and internal silence removal are not implemented. Edge silence trim preserves subtitle timing but metadata duration reflects selected source range, not necessarily final length.
- Transcript/metadata quality, real GPU performance, Windows desktop behavior, installation on the target computer, live YouTube extraction, Whisper inference and Ollama inference require target-machine testing. YouTube heatmaps are opportunistic, not an official public API field. Download failures can be handled with local import.
- The application is local-only, not a public hosted service. Automatic interrupted analysis resume, cache cleanup/retention UI, installer/executable and automatic performance-driven scoring are not included. The Windows batch scripts provide source installation and launch instead. Data/exports can be deleted manually after closing the application; keep anything you want to retain.
- Basic ad detection and content-type inference are heuristic. Captions derived from YouTube JSON3 can have approximate word timing. Always review exports before publishing. Editing filters alone do not establish monetization eligibility, and copyrighted or reused content may be restricted.

## 3.4.1 — GPU dependency checks

In Developer, inspect NVIDIA GPU dependencies, run Retest CUDA & encoders, repair missing packages if necessary, and run Test actual CUDA inference using a locally installed model. See README for limitations and setup.bat --gpu. Keep the app open during package installation. NVENC requires a functional driver library and is not repaired by Python packages.
