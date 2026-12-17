const state = {
  currentJob: null,
  filter: "all",
  selectedIds: new Set(),
  pollTimer: null,
  viewExported: new Set(),
  system: null,
  upload: null,
  starting: false,
  gridKey: null,
  cancelling: false,
  loadingProject: false,
  devBusy: false,
  exportStage: null, hubMode: "projects", hubProjects: [], hubVideos: [], hubRequest: 0,
};

const els = {
  urlInput: document.getElementById("urlInput"),
  contentType: document.getElementById("contentType"),
  maxClips: document.getElementById("maxClips"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  recentJobs: document.getElementById("recentJobs"),
  gpuBadge: document.getElementById("gpuBadge"),
  statusBanner: document.getElementById("statusBanner"),
  statusTitle: document.getElementById("statusTitle"),
  statusMsg: document.getElementById("statusMsg"),
  progressFill: document.getElementById("progressFill"),
  emptyState: document.getElementById("emptyState"),
  jobContent: document.getElementById("jobContent"),
  videoThumb: document.getElementById("videoThumb"),
  videoTitle: document.getElementById("videoTitle"),
  videoChannel: document.getElementById("videoChannel"),
  videoDuration: document.getElementById("videoDuration"),
  heatmapTag: document.getElementById("heatmapTag"),
  clipsGrid: document.getElementById("clipsGrid"),
  filterTabs: document.getElementById("filterTabs"),
  cntAll: document.getElementById("cntAll"),
  cntPending: document.getElementById("cntPending"),
  cntAccepted: document.getElementById("cntAccepted"),
  cntIgnored: document.getElementById("cntIgnored"),
  selectVisibleBtn: document.getElementById("selectVisibleBtn"),
  acceptSelectedBtn: document.getElementById("acceptSelectedBtn"),
  ignoreSelectedBtn: document.getElementById("ignoreSelectedBtn"),
  acceptTopBtn: document.getElementById("acceptTopBtn"),
  layoutMode: document.getElementById("layoutMode"),
  filterPreset: document.getElementById("filterPreset"),
  captionStyle: document.getElementById("captionStyle"),
  burnCaptions: document.getElementById("burnCaptions"),
  normalizeAudio: document.getElementById("normalizeAudio"),
  useNvenc: document.getElementById("useNvenc"),
  renderBtn: document.getElementById("renderBtn"),
  openExportsBtn: document.getElementById("openExportsBtn"),
};

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: opts.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail || "Request failed"));
  }
  return res.json();
}

async function initSystem() {
  try {
    const sys = await api("/api/system");
    state.system = sys;
    const turbo=document.querySelector('#whisperModel option[value="large-v3-turbo"]');
    if(sys.turbo_installed!==undefined){turbo.disabled=!sys.turbo_installed;turbo.textContent=sys.turbo_installed?'Large-v3 Turbo — Faster':'Large-v3 Turbo — Download in Developer';if(!sys.turbo_installed&&document.getElementById('whisperModel').value==='large-v3-turbo')document.getElementById('whisperModel').value='hinglish-apex';}
    document.getElementById("aiConfigHint").textContent = `Ollama: ${sys.semantic_model || "not configured"} · Speaker model: ${sys.diarization_configured ? "configured" : "not configured"}`;
    const encoders=sys.encoders || {};
    const available=Object.entries(encoders).filter(([,v])=>v.ok).sort((a,b)=>b[1].speed-a[1].speed);
    const names={libx264:"CPU",h264_qsv:"Intel QSV",h264_nvenc:"NVIDIA NVENC"};
    els.gpuBadge.textContent=available.length?`${names[available[0][0]]} fastest (${available[0][1].speed}x test)`:"No working encoder detected";
    els.gpuBadge.className="badge "+(available.length?"gpu":"muted");
    els.gpuBadge.title=Object.entries(encoders).map(([k,v])=>`${k}: ${v.ok?v.speed+"x":v.error}`).join("\n");
    els.useNvenc.checked=!!sys.has_nvenc;
    for(const [value,key] of [["intel","h264_qsv"],["nvidia","h264_nvenc"]]) document.querySelector(`#encoder option[value="${value}"]`).disabled=!encoders[key]?.ok;

    els.filterPreset.innerHTML = "";
    for (const p of sys.presets) {
      const opt = document.createElement("option");
      opt.value = p.key;
      opt.textContent = `${p.label}`;
      opt.title = p.description;
      els.filterPreset.appendChild(opt);
    }
    if(window.applyDeveloperPreferences)window.applyDeveloperPreferences();
    applyPerformance();
    sourceControls();
  } catch (err) {
    console.error(err);
  }
}

async function loadRecentJobs() {
  try {
    const jobs = await api("/api/jobs");
    const previous = state.currentJob?.job_id || els.recentJobs.value;
    els.recentJobs.innerHTML = '<option value="">Recent Projects...</option>';
    for (const j of jobs) {
      const opt = document.createElement("option");
      opt.value = j.job_id;
      opt.textContent = `${j.title.slice(0, 42)} (${j.clips.length} clips)`;
      els.recentJobs.appendChild(opt);
    }
    els.recentJobs.value = previous;
    if(document.getElementById("projectHub").open) refreshHub();
    const active=jobs.find(j=>busyStatuses.includes(j.status)||speakerBusy(j));
    if(active&&!state.currentJob&&!state.starting&&!state.loadingProject){renderJob(active);startPolling(active.job_id);} 
  } catch (err) {
    console.error(err);
  }
}

function updateCounts(job) {
  const clips = job?.clips || [];
  const pending = clips.filter((c) => c.status === "pending").length;
  const accepted = clips.filter((c) => c.status === "accepted").length;
  const ignored = clips.filter((c) => c.status === "ignored").length;

  els.cntAll.textContent = clips.length;
  document.getElementById("cntNeedsReview").textContent=clips.filter(c=>c.quality_review?.review_required).length;
  els.cntPending.textContent = pending;
  els.cntAccepted.textContent = accepted;
  els.cntIgnored.textContent = ignored;

  sourceControls();
  els.renderBtn.textContent = job?.status === "rendering" ? "Rendering Shorts…" : `Render Accepted Shorts (${accepted})`;

}

function humanBytes(value) {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${Math.round(value)} B`;
  if (value < 1024**2) return `${(value/1024).toFixed(1)} KiB`;
  if (value < 1024**3) return `${(value/1024**2).toFixed(1)} MiB`;
  return `${(value/1024**3).toFixed(2)} GiB`;
}
function transferPanel(t, upload=false) {
  const panel=document.getElementById("transferPanel");
  panel.classList.toggle("hidden", !t || t.phase === "local");
  if(!t || t.phase === "local") return;
  const set=(id,v)=>document.getElementById(id).textContent=v;
  const done=t.phase === "complete", merging=t.phase === "merging", stopped=t.phase === "stopped";
  set("transferTitle", upload?"Local file upload":stopped?"Source transfer stopped":done?"Source download complete":merging?"Merging downloaded media":t.phase === "preparing"?"Fetching source information":`${t.file_label || "Source"} transfer`);
  set("transferPercent",done?"Complete":stopped?"Stopped":merging?"Merging…":t.percent==null?"—":`${t.percent.toFixed(1)}%`);
  document.getElementById("transferFill").style.width=`${done||merging?100:t.percent??0}%`;
  set("transferBytes",humanBytes(t.downloaded_bytes));
  set("transferTotal",(t.estimated?"~ ":"")+humanBytes(t.total_bytes));
  set("transferRemaining",t.total_bytes==null?"—":humanBytes(Math.max(0,t.total_bytes-(t.downloaded_bytes||0))));
  set("transferSpeed",t.speed_bps==null?"—":humanBytes(t.speed_bps)+`/s${upload?"":` · ${(t.speed_bps*8/1e6).toFixed(2)} Mbps`}`);
  set("transferEta",t.eta_seconds==null?"—":fmtTime(Math.ceil(t.eta_seconds)));
  set("transferSession",humanBytes(t.session_bytes));
  set("transferNote",upload?"Local browser-to-app transfer; not internet usage.":done?`Merged source size: ${humanBytes(t.output_bytes)}. Session bytes include separate video and audio.`:"File totals/ETA refer to the active stream; audio and video may download separately. Speed is transfer throughput, not your internet plan speed.");
}
function speakerBusy(job=state.currentJob){return ["pending","running","cancelling"].includes(job?.speaker?.status);}
function isBusy(){return ["queued","downloading","analyzing","rendering","cancelling"].includes(state.currentJob?.status);}
function locked(){return state.devBusy || !!state.upload || state.starting || state.loadingProject || state.cancelling || isBusy();}
function sourceControls(){
  const busy=locked(), job=state.currentJob, speakerActive=speakerBusy(job), clips=job?.clips||[], hasClips=clips.length>0;
  document.body.classList.toggle("job-busy",busy);
  const modern=job?.pipeline==="ai_first", running=busy||speakerActive, review=modern&&hasClips, exporting=review&&(state.exportStage===job.job_id||job.status==="rendering");
  document.getElementById("importWorkspace").classList.toggle("hidden",running||review);
  document.querySelector(".editor-sidebar").classList.toggle("hidden",!hasClips||(modern&&!exporting));
  document.querySelector(".workspace").classList.toggle("with-editor",hasClips&&(!modern||exporting));
  document.getElementById("reviewActions").classList.toggle("hidden",!review||exporting);
  document.getElementById("finalizePanel").classList.toggle("hidden",!exporting&&(modern||!hasClips));
  document.getElementById("backReview").classList.toggle("hidden",!modern);
  document.querySelector(".batch-toolbar").classList.toggle("hidden",exporting);
  document.getElementById("processingHeading").textContent=job?.message||"Preparing your source";
  document.getElementById("processingDetail").textContent=modern?"Transcribe → recover ASR → clean → summarize → map → edit → rank":"Preparing and analyzing video";
  const stepNames=["Prepare source","Transcribe audio","Recover transcript","Clean content","Summarize","Map chapters","Edit stories","Retry uncovered","Merge & rank"];
  const stageIndex=job?.progress>=98?8:job?.progress>=94?7:job?.progress>=88?6:job?.progress>=83?5:job?.progress>=81?4:job?.progress>=79?3:job?.progress>=76?2:job?.progress>=52?1:0;
  const steps=document.getElementById("processingSteps");steps.replaceChildren();if(modern)for(const [i,name] of stepNames.entries()){const span=document.createElement("span");span.className=i===stageIndex?"current-step":i<stageIndex?"complete-step":"";span.textContent=(i<stageIndex?"✓ ":i===stageIndex?"● ":"○ ")+name;steps.append(span);}

  document.getElementById("finalizeClips").disabled=running||!clips.some(c=>c.status==="accepted");
  document.getElementById("backReview").disabled=running;
  document.getElementById("finalSpeakers").disabled=state.system?.diarization_configured===false||running||!clips.some(c=>c.status==="accepted");
  document.getElementById("finalSpeakerCount").disabled=running||state.system?.diarization_configured===false;
  document.getElementById("finalSpeakerNote").textContent=job?.speaker?.error||(job?.speaker?.status==="done"?`${job.speaker.speakers??0} speakers identified. Results saved.`:job?.speaker?.stage)||(state.system?.diarization_configured===false?"Optional: download Community-1 in Developer to identify speakers, or render now.":"Optional; skip directly to rendering if speaker labels are not needed.");
  document.getElementById("emptyState").classList.toggle("hidden",!running||hasClips);
  document.getElementById("cancelBtn").classList.toggle("hidden",!isBusy()&&!state.upload);
  document.getElementById("topicPanel").classList.toggle("hidden",running||!job?.topics?.length);
  const topicKey=JSON.stringify(job?.topics||[]); const topicRows=document.getElementById("topicRows");
  if(topicRows.dataset.key!==topicKey){topicRows.dataset.key=topicKey;topicRows.replaceChildren();for(const t of job?.topics||[]){const r=document.createElement("p");r.textContent=`${fmtTime(t.start)} – ${fmtTime(t.end)} · ${t.title}`;topicRows.append(r);}document.getElementById("topicCount").textContent=`(${job?.topics?.length||0})`;}

  document.querySelectorAll(".topbar input,.topbar select,.topbar button,#importWorkspace input,#importWorkspace select,#importWorkspace button").forEach(el=>el.disabled=busy||speakerActive);
  els.analyzeBtn.disabled=busy||speakerActive||!els.urlInput.value.trim()||!document.getElementById("rights").checked;
  document.getElementById("importBtn").disabled=busy||speakerActive||!document.getElementById("rights").checked;
  document.getElementById("whisperModel").disabled=busy||speakerActive;
  const drop=document.getElementById("dropZone");
  drop.setAttribute("aria-disabled",String(busy||speakerActive||!document.getElementById("rights").checked));
  drop.tabIndex=busy||speakerActive?-1:0;
  document.querySelectorAll(".editor-sidebar select,.editor-sidebar input,.editor-sidebar button").forEach(el=>el.disabled=busy||!hasClips);
  els.useNvenc.disabled=busy||!hasClips||!state.system?.encoders?.h264_nvenc?.ok;
  els.renderBtn.disabled=busy||speakerActive||!clips.some(c=>c.status==="accepted");
  const exported=clips.some(c=>c.render_status==="done"&&c.export_url);
  document.getElementById("bundleBtn").disabled=busy||!exported;
  els.openExportsBtn.disabled=busy||(!exported&&!job?.report_ready);
  const canRetry=modern&&job?.full_transcript_ready&&job?.authorized&&!running;
  const canFresh=modern&&job?.authorized&&job?.video_path&&!running;
  document.getElementById("analysisTools").classList.toggle("hidden",!canRetry&&!canFresh);
  document.getElementById("freshAnalysisBtn").disabled=!canFresh;
  document.getElementById("dependencyErrorHint").classList.toggle("hidden",running||job?.status!=="error"||!/http (?:error )?403|no module named|yt-dlp/i.test(job?.error||job?.message||""));
  document.getElementById("retryAiBtn").disabled=!canRetry;
  document.getElementById("resumeAiBtn").disabled=!canRetry;
  document.getElementById("analysisReportBtn").disabled=!canRetry;
  document.getElementById("analysisToolNote").textContent=job?.report_error|| (canRetry?"Each option creates a new project. Reuse worker cache skips valid unchanged stages.":"");
  const reportBtn=document.getElementById("reportBtn"), reportNote=document.getElementById("reportNote");
  reportBtn.classList.toggle("hidden",running||!job?.report_ready);
  reportBtn.disabled=running||!job?.report_ready;
  reportNote.classList.toggle("hidden",running||!(job?.report_ready||job?.report_error));
  reportNote.textContent=job?.report_error|| (job?.report_ready?"Latest analysis or render snapshot · saved with exports.":"");
  for(const el of [els.selectVisibleBtn,els.acceptSelectedBtn,els.ignoreSelectedBtn,els.acceptTopBtn])el.disabled=busy||!hasClips;
  els.acceptSelectedBtn.disabled=els.ignoreSelectedBtn.disabled=busy||(modern&&speakerActive)||!state.selectedIds.size;
  els.acceptTopBtn.disabled=busy||(modern&&speakerActive)||!clips.some(c=>c.score>=80&&!c.quality_review?.review_required&&c.status!=="accepted");
  document.querySelectorAll("#filterTabs button,#clipsGrid button,#clipsGrid input").forEach(el=>el.disabled=busy||(modern&&speakerActive));
  document.querySelectorAll("#clipsGrid a[download]").forEach(el=>{el.tabIndex=busy?-1:0;el.setAttribute("aria-disabled",String(busy));});
  document.getElementById("analysisPrompt").disabled=busy||speakerActive||!document.getElementById("customPromptEnabled").checked;
  document.getElementById("speakerCount").disabled=busy||speakerActive||!document.getElementById("speakerDiarization").checked;
  document.getElementById("skipSpeaker").classList.toggle("hidden",!speakerActive);
  document.getElementById("skipSpeaker").disabled=job?.speaker?.status==="cancelling";
  updateHubControls();
  if(window.updateDeveloperControls)window.updateDeveloperControls();
  document.getElementById("cancelBtn").disabled=state.cancelling||job?.status==="cancelling"||(!state.upload&&!isBusy());
}
function put(id,value){const el=document.getElementById(id);if(el.textContent!==String(value))el.textContent=value;}
function progress(value, unknown=false){
  const n=Math.max(0,Math.min(100,Number(value)||0));
  els.progressFill.style.width=`${n}%`;
  put("overallPercent",unknown?"—":`${n}%`);
  const track=document.getElementById("overallTrack");
  if(unknown)track.removeAttribute("aria-valuenow");else track.setAttribute("aria-valuenow",String(n));
}
function message(title,detail,kind,value,unknown=false){
  els.statusBanner.classList.remove("hidden");els.statusBanner.dataset.state=kind;
  const active=["working","queued","downloading","analyzing","rendering","cancelling"].includes(kind)||speakerBusy();
  document.getElementById("overallTrack").classList.toggle("hidden",!active||speakerBusy()&&!isBusy());
  document.getElementById("overallPercent").classList.toggle("hidden",!active||speakerBusy()&&!isBusy());
  put("statusTitle",title);put("statusMsg",detail);els.statusMsg.title=detail;progress(value,unknown);
}
function clearPanels(){if(!speakerBusy())document.getElementById("speakerPanel").classList.add("hidden");transferPanel(null);document.getElementById("analysisPanel").classList.add("hidden");document.getElementById("renderPanel").classList.add("hidden");}
function startMessage(title,detail){clearPanels();message(title,detail,"working",0,true);}
function showError(detail){clearPanels();message("REQUEST FAILED",detail,"error",0,true);}
function updateAnalysisPanel(job) {
  const panel=document.getElementById("analysisPanel"), a=job?.analysis;
  if(!a?.stage || !["analyzing","cancelling"].includes(job.status)||job.clips?.length&&job.status==="cancelling"){panel.classList.add("hidden");return;}
  panel.classList.remove("hidden");
  const put=(id,value)=>document.getElementById(id).textContent=value;
  const now=Date.now()/1000, active=job.status==="analyzing"||job.status==="cancelling";
  const delta=active?Math.max(0,now-(a.updated_at||now)):0;
  put("analysisStage",a.stage);put("analysisDevice",a.device||"—");document.getElementById("analysisDevice").title=a.device||"";
  put("analysisPercent",a.percent==null?"Working…":`${a.percent}%`);
  document.getElementById("analysisFill").parentElement.classList.toggle("indeterminate",a.percent==null);
  document.getElementById("analysisFill").style.width=`${a.percent||0}%`;
  const ai=a.stage==="Local AI semantic review"; const batch=a.unit==="batches";
  put("analysisMedia",a.total_seconds==null?"—":batch?`${a.processed_seconds} / ${a.total_seconds} batches`:ai?`${a.processed_seconds} / ${a.total_seconds} clips`:`${fmtTime(a.processed_seconds||0)} / ${fmtTime(a.total_seconds)}`);
  put("analysisSpeed",(a.speed!=null||a.tokens_per_second!=null||a.last_tokens_per_second!=null)&&active&&delta<30?(batch?(a.tokens_per_second!=null?`${a.tokens_per_second} tokens/s`:a.last_tokens_per_second!=null?`${a.last_tokens_per_second} tokens/s (last batch)`:`${a.speed} batches/s`):ai?`${a.speed} clips/s`:`${a.speed}x real time`):"—");
  put("analysisElapsed",fmtTime((a.stage_elapsed||0)+delta));
  put("analysisTotalElapsed",fmtTime(Math.max(0,(a.finished_at||now)-(a.started_at||now))));
  put("analysisEta",a.eta_seconds!=null&&active&&delta<30?fmtTime(a.eta_seconds):active?(a.percent==null?"Not measurable":"Calculating…"):"—");
  put("analysisNote",`${job.analysis_mode==="fast"?"Fast mode: speech analysis covers shortlisted windows, not the entire source. ":"Full mode: speech analysis covers the whole source. "}ETA is for the current stage only; model loading and long segments may delay updates.${batch&&a.stream_chunks?` Receiving response: ${a.stream_chunks} chunks.`:""}`);
}
setInterval(()=>{if(!state.upload&&!state.starting&&state.currentJob?.status==="analyzing")updateAnalysisPanel(state.currentJob);},1000);
function updateBanner(job) {
  if(!job){clearPanels();message("READY TO IMPORT","Choose a source video to begin.","idle",0,true);return;}
  const rendering=job.status==="rendering"||(job.status==="cancelling"&&job.clips?.some(c=>["queued","rendering"].includes(c.render_status)));
  const transferring=job.status==="downloading"||(job.status==="cancelling"&&!rendering&&!job.analysis?.stage);
  transferPanel(transferring&&job.transfer?job.transfer:null);
  updateAnalysisPanel(job);
  if(rendering)document.getElementById("analysisPanel").classList.add("hidden");
  document.getElementById("renderPanel").classList.toggle("hidden",!rendering);
  if(rendering){
    const c=job.clips.find(c=>c.render_status==="rendering");
    const p=c?.render_progress||0;
    put("renderStage",c?.render_stage||"Preparing batch");put("renderPercent",`${p}%`);
    document.getElementById("renderFill").style.width=`${p}%`;
    const batch=(job.message||"").match(/(?:Clip|Rendering) (\d+)[/](\d+)/i);
    put("renderCount",batch?`${batch[1]} / ${batch[2]}`:"Preparing…");
    put("renderEncoder",c?.encoder_used||"Waiting…");
    put("renderSpeed",c?.encode_speed?`${c.encode_speed.toFixed(2)}x`:"—");
    put("renderEta",c?.eta_seconds!=null?fmtTime(Math.ceil(c.eta_seconds)):"—");
  }
  const titles={ready:"ANALYSIS COMPLETE",done:"EXPORT COMPLETE",partial:"PARTIAL SUCCESS",error:"JOB FAILED",cancelled:"CANCELLED",cancelling:"CANCELLING",queued:"QUEUED",downloading:"DOWNLOADING",analyzing:"ANALYZING",rendering:"RENDERING"};
  const text=[job.error||job.message,...(job.warnings||[])].filter(Boolean).join(" · ");
  message(titles[job.status]||job.status.toUpperCase(),text,job.status,job.progress);
}

function getVisibleClips(job) {
  const clips = job?.clips || [];
  if(job?.pipeline==="ai_first"&&state.exportStage===job.job_id)return clips.filter(c=>c.status==="accepted");
  if (state.filter === "all") return clips;
  if (state.filter === "needs-review") return clips.filter(c=>c.quality_review?.review_required);
  return clips.filter((c) => c.status === state.filter);
}

function renderJob(job, polling = false) {
  if(state.currentJob?.job_id!==job?.job_id){state.exportStage=job?.pipeline==="ai_first"&&(["done","partial","rendering"].includes(job.status))?job.job_id:null;state.filter="all";}
  state.currentJob = job;
  if(job){const card=state.hubProjects.find(p=>p.job_id===job.job_id);if(card){Object.assign(card,{status:job.status,progress:job.progress,message:job.message,clip_count:job.clips?.length||0,accepted_count:job.clips?.filter(c=>c.status==="accepted").length||0,exported_count:job.clips?.filter(c=>c.render_status==="done").length||0});if(document.getElementById("projectHub").open)renderHub();}}
  updateBanner(job);
  updateSpeakerPanel(job);

  if (!job || !job.clips || job.clips.length === 0) {
    if (els.clipsGrid.firstChild) els.clipsGrid.replaceChildren();
    state.gridKey = null;
    els.jobContent.classList.add("hidden");
    els.emptyState.classList.remove("hidden");
    if (job && (["ready", "done"].includes(job.status)||job.full_transcript_ready&&!isBusy())) {
      els.emptyState.classList.add("hidden");
      els.jobContent.classList.remove("hidden");
      els.videoTitle.textContent=job.title;els.videoChannel.textContent=job.channel||"";els.videoDuration.textContent=fmtTime(job.duration||0);
    }
    updateCounts(job);
    return;
  }

  els.emptyState.classList.add("hidden");
  els.jobContent.classList.remove("hidden");

  if (els.videoThumb.getAttribute("src") !== (job.thumbnail || "")) els.videoThumb.src = job.thumbnail || "";
  els.videoTitle.textContent = job.title;
  els.videoChannel.textContent = job.channel || "YouTube";
  els.videoDuration.textContent = fmtTime(job.duration || 0);
  els.heatmapTag.textContent = job.pipeline==="ai_first" ? `AI-first · ${job.ai_category||"Unclassified"} · ${job.topics?.length||0} topics` : job.has_heatmap
    ? "YouTube Most Replayed Heatmap Active"
    : "Audio Energy + Speech Hook Mode";

  updateCounts(job);

  const visible = getVisibleClips(job);
  const busy = ["queued","downloading","analyzing","rendering","cancelling"].includes(job.status);
  const gridKey = JSON.stringify([job.job_id, state.filter, busy, visible.map(c => c.id)]);
  // A polling tick must never replace the video elements during a running batch.
  // Keep the same card DOM and update its small status area only when it changes.
  if (polling && (busy||speakerBusy(job)) && state.gridKey === gridKey) {
    const cards = Array.from(els.clipsGrid.children);
    if (cards.length === visible.length) {
      visible.forEach((clip, index) => {
        const status = cards[index].querySelector(".clip-render-status");
        const html = renderStatusHtml(clip, state.viewExported.has(clip.id), busy);
        if (status && status.dataset.lastHtml !== html) {
          status.innerHTML = html;
          status.dataset.lastHtml = html;
        }
      });
      return;
    }
  }
  state.gridKey = gridKey;
  const fragment = document.createDocumentFragment();
  for (const clip of visible) fragment.appendChild(buildClipCard(job, clip));
  els.clipsGrid.replaceChildren(fragment);
  sourceControls();
}

function buildClipCard(job, clip) {
  const card = document.createElement("div");
  card.className = `clip-card status-${clip.status}`;
  const showingExport = state.viewExported.has(clip.id) && clip.export_url;
  const busy = ["queued","downloading","analyzing","rendering","cancelling"].includes(job.status);

  const videoSrc = showingExport
    ? clip.export_url
    : `${job.video_stream_url}#t=${clip.start},${clip.end}`;

  card.innerHTML = `
    <div class="clip-header">
      <div class="clip-left">
        <input type="checkbox" class="clip-select" data-id="${clip.id}" ${
    state.selectedIds.has(clip.id) ? "checked" : ""
  } />
        <strong>#${clip.index}</strong>
        <span class="score-pill">Score ${clip.score}/100</span>${clip.quality_review?.review_required?'<span class="signal-pill">Needs review</span>':''}
      </div>
      <span class="status-pill ${clip.status}">${clip.status}</span>
    </div>

    <div class="video-wrap ${showingExport ? "vertical" : ""}">
      <video controls preload="none" src="${videoSrc}"></video>
    </div>

    <div class="clip-body">
      <div class="signals">
        ${clip.signals.map((s) => `<span class="signal-pill">${escapeHtml(s)}</span>`).join("")}
      </div>

      ${clip.quality_review?`<details class="panel-sub"><summary>Editor assessment · original selection</summary><div>${escapeHtml(clip.quality_review.status||"")} · ${escapeHtml(clip.quality_review.topic||"")}</div><div>${["hook","context","completeness","payoff","value","editor_score","reliability"].filter(k=>Number.isFinite(clip.quality_review[k])).map(k=>`${k}: ${clip.quality_review[k]}/100`).join(" · ")}</div><div>${escapeHtml(clip.quality_review.reason||"")}</div>${clip.quality_review.visual_notes?`<div>Sampled frames: ${escapeHtml(clip.quality_review.visual_notes)}</div>`:""}</details>`:""}
      <div class="trim-row">
        <div class="trim-box">
          <label>Start (s)</label>
          <div class="nudge-group">
            <button class="nudge-btn" data-act="s-minus">-1s</button>
            <input type="number" step="0.5" class="start-input" value="${clip.start}" />
            <button class="nudge-btn" data-act="s-plus">+1s</button>
          </div>
        </div>
        <div class="trim-box">
          <label>End (s)</label>
          <div class="nudge-group">
            <button class="nudge-btn" data-act="e-minus">-1s</button>
            <input type="number" step="0.5" class="end-input" value="${clip.end}" />
            <button class="nudge-btn" data-act="e-plus">+1s</button>
          </div>
        </div>
        <div class="duration-badge">${clip.duration.toFixed(1)}s</div>
      </div>

<div class="clip-input-group">
        <label>Shorts Title</label>
        <input type="text" class="title-input" value="${escapeAttr(clip.title_idea || "")}" />
      </div>

      <div class="caption-card-row"><span class="panel-sub">${clip.caption_overrides===null||clip.caption_overrides===undefined?"Automatic captions":clip.caption_overrides.length?"Manual captions saved":"Captions removed"}</span><button type="button" class="btn ghost sm edit-captions">Edit captions</button></div>

      <div class="clip-actions">
        <button class="btn ${clip.status === "accepted" ? "success" : "ghost"} accept-btn">Accept</button>
        <button class="btn ${clip.status === "ignored" ? "danger" : "ghost"} ignore-btn">Ignore</button>
      </div>

      <div class="clip-render-status" style="display:contents">${renderStatusHtml(clip, showingExport, busy)}</div>
    </div>
  `;

  card.querySelector(".clip-render-status").dataset.lastHtml = renderStatusHtml(clip, showingExport, busy);
  const videoEl = card.querySelector("video");
  if (!showingExport) {
    videoEl.addEventListener("play", () => {
      if (videoEl.currentTime < clip.start || videoEl.currentTime >= clip.end) {
        videoEl.currentTime = clip.start;
      }
    });
    videoEl.addEventListener("timeupdate", () => {
      if (videoEl.currentTime >= clip.end) {
        videoEl.pause();
        videoEl.currentTime = clip.start;
      }
    });
  }

  card.querySelector(".clip-select").addEventListener("change", (e) => {
    if (e.target.checked) state.selectedIds.add(clip.id);
    else state.selectedIds.delete(clip.id);
    sourceControls();
  });

  const startInput = card.querySelector(".start-input");
  const endInput = card.querySelector(".end-input");
  const saveTrim = async (newStart, newEnd) => {
    const updated = await api(`/api/jobs/${job.job_id}/clips/${clip.id}`, {
      method: "PATCH",
      body: JSON.stringify({ start: newStart, end: newEnd }),
    });
    Object.assign(clip, updated);
    renderJob(state.currentJob);
  };

  card.querySelector('[data-act="s-minus"]').onclick = () =>
    saveTrim(Math.max(0, clip.start - 1), clip.end);
  card.querySelector('[data-act="s-plus"]').onclick = () =>
    saveTrim(Math.min(clip.end - 2, clip.start + 1), clip.end);
  card.querySelector('[data-act="e-minus"]').onclick = () =>
    saveTrim(clip.start, Math.max(clip.start + 2, clip.end - 1));
  card.querySelector('[data-act="e-plus"]').onclick = () =>
    saveTrim(clip.start, Math.min(job.duration || clip.end + 1, clip.end + 1));

  startInput.onchange = () => saveTrim(parseFloat(startInput.value) || 0, clip.end);
  endInput.onchange = () => saveTrim(clip.start, parseFloat(endInput.value) || clip.end);



  card.querySelector(".edit-captions").onclick=()=>openCaptionEditor(job,clip);
  card.querySelector(".title-input").onchange = async (e) => {
    const updated = await api(`/api/jobs/${job.job_id}/clips/${clip.id}`, {
      method: "PATCH",
      body: JSON.stringify({ title_idea: e.target.value }),
    });
    Object.assign(clip, updated);
  };

  card.querySelector(".accept-btn").onclick = async () => {
    const updated = await api(`/api/jobs/${job.job_id}/clips/${clip.id}`, {
      method: "PATCH",
      body: JSON.stringify({ status: "accepted" }),
    });
    Object.assign(clip, updated);
    renderJob(state.currentJob);
  };

  card.querySelector(".ignore-btn").onclick = async () => {
    const updated = await api(`/api/jobs/${job.job_id}/clips/${clip.id}`, {
      method: "PATCH",
      body: JSON.stringify({ status: "ignored" }),
    });
    Object.assign(clip, updated);
    renderJob(state.currentJob);
  };

  const previewShortBtn = card.querySelector(".toggle-export-btn");
  if (previewShortBtn) {
    previewShortBtn.onclick = () => {
      if (state.viewExported.has(clip.id)) state.viewExported.delete(clip.id);
      else state.viewExported.add(clip.id);
      renderJob(state.currentJob);
    };
  }

  const metricsBtn=card.querySelector(".metrics-btn");
  if(metricsBtn) metricsBtn.onclick=async()=>{try {const m={}; for(const k of ["views","likes","comments"]){const v=prompt(`Enter ${k}`,clip.metrics?.[k]||0);if(v===null)return; if(!/^\d+$/.test(v))throw Error("Enter a non-negative integer");m[k]=Number(v);}Object.assign(clip,await api(`/api/jobs/${job.job_id}/clips/${clip.id}/metrics`,{method:"POST",body:JSON.stringify(m)}));alert("Metrics saved.");}catch(e){alert(e.message);}};
  if (["queued","downloading","analyzing","rendering","cancelling"].includes(job.status)) card.querySelectorAll("button,input").forEach(el=>el.disabled=true);
  return card;
}

function renderStatusHtml(clip, showingExport, busy = false) {
  if (clip.render_status === "idle") return "";
  if (clip.render_status === "queued") {
    return `<div class="render-bar"><span>Queued for export...</span></div>`;
  }
  if (clip.render_status === "rendering") {
    return `<div class="render-bar"><span>${escapeHtml(clip.render_stage || "Rendering")} ${clip.render_progress || 0}% ${escapeHtml(clip.encoder_used || "")} ${clip.eta_seconds!=null?`· ETA ${Math.round(clip.eta_seconds)}s`:""}</span></div>`;
  }
  if (clip.render_status === "cancelled") return `<div class="render-bar"><span>Cancelled</span></div>`;
  if (clip.render_status === "error") {
    return `<div class="render-bar" style="color:#f87171;"><span>Error: ${escapeHtml(clip.render_error || "Render failed")}</span></div>`;
  }
  if (clip.render_status === "done") {
    if (busy) return `<div class="render-bar"><span style="color:#4ade80;">Short Ready</span></div>`;
    return `
      <div class="render-bar">
        <span style="color:#4ade80;">Short Ready</span>
        <a class="btn ghost sm" href="${escapeAttr(clip.export_url.replace("/exports/","/download/"))}" download>Download</a><button class="btn ghost sm metrics-btn">Metrics</button><button class="btn ghost sm toggle-export-btn">${showingExport ? "View Original" : "Preview 9:16 Short"}</button>
      </div>
    `;
  }
  return "";
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeAttr(str) {
  return escapeHtml(str).replace(/"/g, "&quot;");
}

function startPolling(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  let requesting = false;
  const timer = setInterval(async () => {
    if (requesting) return;
    requesting = true;
    try {
      const job = await api(`/api/jobs/${jobId}`);
      const busy = ["queued", "downloading", "analyzing", "rendering", "cancelling"].includes(job.status);
      if (state.pollTimer !== timer || state.currentJob?.job_id !== jobId) return;
      renderJob(job, true);
      if (!busy&&!speakerBusy(job)) {
        clearInterval(timer);
        state.pollTimer = null;
        loadRecentJobs();
      }
    } catch (err) {
      console.error(err);
      put("statusMsg", "Status connection interrupted; retrying…");
    } finally {
      requesting = false;
    }
  }, 1200);
  state.pollTimer = timer;
}

els.analyzeBtn.onclick = async () => {
  if (locked()||speakerBusy()) return;
  const url = els.urlInput.value.trim();
  if (!document.getElementById("rights").checked) return alert("Confirm you have source rights first.");
  if (!url) return alert("Please paste a YouTube video link first.");

  const ct = els.contentType.value;
  if (state.system?.content_profiles?.[ct]) {
    const prof = state.system.content_profiles[ct];
    if(document.getElementById("performance").value!=="fast") els.layoutMode.value = prof.default_layout;
    if(document.getElementById("performance").value!=="fast") els.filterPreset.value = prof.default_filter;
  }

  state.selectedIds.clear();
  state.viewExported.clear();
  state.starting=true; sourceControls(); startMessage("STARTING ANALYSIS","Preparing your source…");
  try {
    const job = await api("/api/jobs/analyze", {
      method: "POST",
      body: JSON.stringify({
        url, ...analysisOptions(),
      }),
    });
    renderJob(job);
    startPolling(job.job_id);
  } catch (err) {
    showError(err.message);
  } finally {state.starting=false; sourceControls();}
};

async function openProject(jid) {
  if(!jid||locked()||speakerBusy())return;
  state.loadingProject=true;sourceControls();startMessage("OPENING PROJECT","Loading saved clips…");
  state.selectedIds.clear();state.viewExported.clear();
  if(state.pollTimer)clearInterval(state.pollTimer);state.pollTimer=null;
  try{const job=await api(`/api/jobs/${jid}`);renderJob(job);if(isBusy()||speakerBusy())startPolling(jid);}
  catch(e){showError(e.message);}finally{state.loadingProject=false;sourceControls();}
}
els.recentJobs.onchange=()=>openProject(els.recentJobs.value);

els.filterTabs.onclick = (e) => {
  const btn = e.target.closest(".tab");
  if (!btn || locked()) return;
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  btn.classList.add("active");
  state.filter = btn.dataset.filter;
  if (state.currentJob) renderJob(state.currentJob);
};

els.selectVisibleBtn.onclick = () => {
  if (!state.currentJob || locked()) return;
  const visible = getVisibleClips(state.currentJob);
  const allSelected = visible.every((c) => state.selectedIds.has(c.id));
  if (allSelected) {
    visible.forEach((c) => state.selectedIds.delete(c.id));
  } else {
    visible.forEach((c) => state.selectedIds.add(c.id));
  }
  renderJob(state.currentJob);
};

async function batchSet(status) {
  if (!state.currentJob || locked()) return;
  const ids = Array.from(state.selectedIds);
  if (ids.length === 0) return alert("Select one or more clips first using the checkboxes.");
  const job = await api(`/api/jobs/${state.currentJob.job_id}/clips/batch-status`, {
    method: "POST",
    body: JSON.stringify({ clip_ids: ids, status }),
  });
  state.selectedIds.clear();
  renderJob(job);
}

els.acceptSelectedBtn.onclick = () => batchSet("accepted");
els.ignoreSelectedBtn.onclick = () => batchSet("ignored");

els.acceptTopBtn.onclick = async () => {
  if (!state.currentJob || locked()) return;
  const ids = state.currentJob.clips.filter((c) => c.score >= 80&&!c.quality_review?.review_required).map((c) => c.id);
  if (ids.length === 0) return alert("No clips with score 80+ found.");
  const job = await api(`/api/jobs/${state.currentJob.job_id}/clips/batch-status`, {
    method: "POST",
    body: JSON.stringify({ clip_ids: ids, status: "accepted" }),
  });
  renderJob(job);
};

els.renderBtn.onclick = async () => {
  if (!state.currentJob || locked()||speakerBusy()) return;
  state.starting=true;sourceControls();startMessage("STARTING RENDER","Preparing accepted clips…");
  try {const job = await api(`/api/jobs/${state.currentJob.job_id}/render`, {
    method: "POST",
    body: JSON.stringify({
      settings: {
        layout: els.layoutMode.value,
        filter_preset: els.filterPreset.value,
        burn_captions: els.burnCaptions.checked,
        caption_style: els.captionStyle.value,
        normalize_audio: els.normalizeAudio.checked,
        use_nvenc: els.useNvenc.checked,
        performance: document.getElementById("performance").value,
        resolution: Number(document.getElementById("resolution").value),
        encoder: document.getElementById("encoder").value,
        face_tracking: document.getElementById("faceTracking").value,
        trim_silence: document.getElementById("trimSilence").checked,
        dynamic_crop: document.getElementById("faceTracking").value === "dynamic",
        subtle_zoom: document.getElementById("subtleZoom").checked,
      },
    }),
  });
  renderJob(job);
  startPolling(job.job_id);
  }catch(e){showError(e.message);}finally{state.starting=false;sourceControls();}
};

els.openExportsBtn.onclick = async () => {
  if (!state.currentJob || locked()) return;
  await api(`/api/jobs/${state.currentJob.job_id}/open-exports`, { method: "POST" });
};

function analysisOptions(){return {pipeline:"ai_first",fresh_transcription:document.getElementById("freshTranscription").checked,min_duration:Number(document.getElementById("minClipDuration").value)||8,max_duration:Number(document.getElementById("maxClipDuration").value)||120,visual_model:document.getElementById("visionModel").value.trim(),authorized:document.getElementById("rights").checked,content_type:"auto",source_resolution:Number(document.getElementById("sourceResolution").value),analysis_mode:document.getElementById("analysisMode").value,use_whisper:true,whisper_model:document.getElementById("whisperModel").value,use_semantic:document.getElementById("semantic").checked,ai_discovery:document.getElementById("aiDiscovery").checked,speaker_diarization:document.getElementById("speakerDiarization").checked,num_speakers:document.getElementById("speakerCount").value?Number(document.getElementById("speakerCount").value):null,analysis_prompt:document.getElementById("customPromptEnabled").checked?document.getElementById("analysisPrompt").value.trim():""};}
function chooseFile(){
  if(locked()||speakerBusy())return;
  if(!document.getElementById("rights").checked)return alert("Confirm source rights first.");
  document.getElementById("localFile").click();
}
function importFile(file){
  if(!file||locked()||speakerBusy())return;
  if(!document.getElementById("rights").checked)return alert("Confirm source rights first.");
  if(!/\.(mp4|mov|mkv|webm|avi|m4v)$/i.test(file.name))return alert("Choose a supported video file.");
  if(!file.size||file.size>8*1024**3)return alert("Choose a nonempty video up to 8 GiB.");
  const form=new FormData();form.append("file",file);form.append("settings",JSON.stringify(analysisOptions()));
  const xhr=new XMLHttpRequest();state.upload=xhr;sourceControls();
  const start=performance.now();
  startMessage("IMPORTING",file.name);progress(0);
  document.getElementById("cancelBtn").disabled=false;
  transferPanel({phase:"downloading",downloaded_bytes:0,total_bytes:file.size,percent:0,session_bytes:0},true);
  xhr.upload.onprogress=e=>{
    const ratio=e.lengthComputable&&e.total?Math.min(1,e.loaded/e.total):Math.min(1,e.loaded/file.size);
    const bytes=Math.round(file.size*ratio), speed=bytes/Math.max(.001,(performance.now()-start)/1000);
    progress(Math.round(ratio*100));
    transferPanel({phase:"downloading",downloaded_bytes:bytes,total_bytes:file.size,percent:ratio*100,speed_bps:speed,eta_seconds:speed?(file.size-bytes)/speed:null,session_bytes:bytes},true);
    if(ratio===1)els.statusMsg.textContent="Saving and validating local video…";
  };
  const finish=()=>{state.upload=null;sourceControls();document.getElementById("cancelBtn").disabled=!isBusy();};
  const fail=msg=>{finish();clearPanels();message("IMPORT STOPPED",msg,"cancelled",0,true);};
  xhr.onload=()=>{
    let result;try{result=JSON.parse(xhr.responseText);}catch{fail("Invalid server response");return;}
    if(xhr.status<200||xhr.status>=300){fail(typeof result.detail==="string"?result.detail:JSON.stringify(result.detail));return;}
    state.selectedIds.clear();state.viewExported.clear();finish();renderJob(result);startPolling(result.job_id);
  };
  xhr.onerror=()=>fail("Local transfer failed. Try selecting the file again.");
  xhr.onabort=()=>fail("Local transfer cancelled. Check Recent Projects if the server had already accepted it.");
  xhr.open("POST","/api/jobs/import");xhr.send(form);
}
document.getElementById("importBtn").onclick=chooseFile;
document.getElementById("localFile").onchange=e=>{importFile(e.target.files[0]);e.target.value="";};
const dropZone=document.getElementById("dropZone");
dropZone.onclick=chooseFile;
dropZone.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();chooseFile();}};
window.addEventListener("dragover",e=>{if(Array.from(e.dataTransfer?.types||[]).includes("Files")){e.preventDefault();dropZone.classList.add("drag-active");}});
window.addEventListener("dragleave",e=>{if(!e.relatedTarget)dropZone.classList.remove("drag-active");});
window.addEventListener("drop",e=>{if(e.dataTransfer?.files?.length){e.preventDefault();dropZone.classList.remove("drag-active");if(e.dataTransfer.files.length!==1)return alert("Choose one source video at a time.");importFile(e.dataTransfer.files[0]);}});
document.getElementById("cancelBtn").onclick=async()=>{
  if(state.upload){state.upload.abort();return;}
  if(!isBusy()||state.cancelling||state.currentJob?.status==="cancelling")return;
  const jid=state.currentJob.job_id;state.cancelling=true;sourceControls();
  if(state.pollTimer)clearInterval(state.pollTimer);state.pollTimer=null;
  put("statusTitle","CANCELLING");
  try{renderJob(await api(`/api/jobs/${jid}/cancel`,{method:"POST"}));}
  catch(e){put("statusMsg",e.message);}
  finally{state.cancelling=false;sourceControls();if(isBusy()||speakerBusy())startPolling(jid);}
};
document.getElementById("openDependencyPanel").onclick=()=>{document.getElementById("developerTab").click();document.getElementById("dependencyPanel").scrollIntoView({block:"start"});};
document.getElementById("freshAnalysisBtn").onclick=async()=>{
  const job=state.currentJob;if(locked()||speakerBusy()||!job?.video_path)return;
  if(!confirm("Create a new project with fresh transcription and AI analysis? Reuse the source video, bypass ASR and AI caches, and preserve existing edits and exports."))return;
  state.starting=true;sourceControls();
  try{const newJob=await api(`/api/jobs/${job.job_id}/fresh-analysis`,{method:"POST",body:JSON.stringify({...analysisOptions(),authorized:true,fresh_transcription:true})});state.selectedIds.clear();state.viewExported.clear();state.exportStage=null;renderJob(newJob);startPolling(newJob.job_id);}
  catch(e){showError(e.message);}finally{state.starting=false;sourceControls();}
};
async function retryWorkers(reuseCache=false){
  if(locked()||speakerBusy()||!state.currentJob?.full_transcript_ready)return;
  const job=state.currentJob;
  if(!confirm(reuseCache?"Create a new project using the saved transcript and valid unchanged worker responses?":"Create a new AI analysis project using the saved transcript? Existing edits and exports are preserved."))return;
  state.starting=true;sourceControls();
  try{const newJob=await api(`/api/jobs/${job.job_id}/retry-ai`,{method:"POST",body:JSON.stringify({pipeline:"ai_first",authorized:true,reuse_worker_cache:reuseCache,analysis_prompt:job.analysis_prompt||"",visual_model:job.visual_model||"",min_duration:Number(document.getElementById("minClipDuration").value)||8,max_duration:Number(document.getElementById("maxClipDuration").value)||120})});state.exportStage=null;renderJob(newJob);startPolling(newJob.job_id);}
  catch(e){put("statusMsg",e.message);}finally{state.starting=false;sourceControls();}
};
document.getElementById("retryAiBtn").onclick=()=>retryWorkers(false);
document.getElementById("resumeAiBtn").onclick=()=>retryWorkers(true);
document.getElementById("analysisReportBtn").onclick=async()=>{
  const job=state.currentJob;if(locked()||speakerBusy()||!job?.full_transcript_ready)return;
  try{const updated=await api(`/api/jobs/${job.job_id}/diagnostic-report`,{method:"POST"});renderJob(updated);if(!updated.report_ready)throw Error(updated.report_error||"Report unavailable");window.location.href=`/api/jobs/${job.job_id}/diagnostic-report`;}
  catch(e){put("statusMsg",e.message);}
};
document.getElementById("reportBtn").onclick=()=>{if(state.currentJob?.report_ready&&!locked()&&!speakerBusy())window.location.href=`/api/jobs/${state.currentJob.job_id}/diagnostic-report`;};
document.getElementById("bundleBtn").onclick=()=>{if(state.currentJob&&!locked())window.location.href=`/api/jobs/${state.currentJob.job_id}/bundle`;};
window.addEventListener("unhandledrejection",e=>{e.preventDefault();alert(e.reason?.message||String(e.reason));});
const busyStatuses=["queued","downloading","analyzing","rendering","cancelling"];
const hub=id=>document.getElementById(id);
function updateHubControls(){
  const busy=locked()||speakerBusy();
  document.querySelectorAll("#hubItems button[data-mutate]").forEach(el=>el.disabled=busy||el.dataset.unavailable==="true"||(el.dataset.mutate==="reuse"&&!hub("rights").checked));
}
function hubText(parent,tag,text,cls){const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;parent.append(el);return el;}
function hubButton(parent,label,action,kind,unavailable=false){const el=hubText(parent,"button",label,"btn ghost sm");el.type="button";el.dataset.mutate=kind;el.dataset.unavailable=String(unavailable);el.onclick=action;return el;}
function renderHub(){
  const projects=state.hubMode==="projects", q=hub("hubSearch").value.trim().toLowerCase(), filter=hub("hubStatus").value;
  hub("projectsView").setAttribute("aria-pressed",String(projects));hub("libraryView").setAttribute("aria-pressed",String(!projects));hub("hubStatus").hidden=!projects;
  const all=projects?state.hubProjects:state.hubVideos;
  const items=all.filter(x=>`${x.name||""} ${x.title||""} ${x.channel||""}`.toLowerCase().includes(q)&&(!projects||filter==="all"||(filter==="active"?busyStatuses.includes(x.status):x.status===filter)));
  hub("hubCount").textContent=`${state.hubProjects.length} projects · ${state.hubVideos.length} videos`;
  const root=hub("hubItems");root.replaceChildren();
  if(!items.length)hubText(root,"p",all.length?"No matching results.":projects?"No projects yet. Import a video to begin.":"No cached sources yet.","panel-sub");
  for(const x of items){
    const card=document.createElement("article");card.className="hub-card";root.append(card);
    hubText(card,"h3",projects?x.name:x.title);
    if(projects&&x.name!==x.title)hubText(card,"p",x.title,"panel-sub");
    hubText(card,"span",projects?x.status.replaceAll("_"," "):x.available?"Available":"File missing",`hub-state ${projects?x.status:x.available?"ready":"error"}`);
    hubText(card,"p",projects?`${fmtTime(x.duration)} · ${x.clip_count} clips · ${x.accepted_count} accepted · ${x.exported_count} exported`:`${fmtTime(x.duration)} · ${x.project_count} projects · ${x.channel||"Local source"}`,"panel-sub");
    if(projects){const bar=document.createElement("progress");bar.max=100;bar.value=x.progress||0;bar.setAttribute("aria-label","Project progress");card.append(bar);hubText(card,"p",`${x.progress}% · ${x.message||""}`,"hub-detail");if(!x.source_available)hubText(card,"p","Source unavailable or not yet imported.","hub-detail");}
    const actions=document.createElement("div");actions.className="hub-actions";card.append(actions);
    if(projects){hubButton(actions,"Open project",()=>openProject(x.job_id),"open");hubButton(actions,"Rename",async()=>{if(locked())return;const name=prompt("Project name",x.name);if(name===null)return;try{await api(`/api/projects/${x.job_id}`,{method:"PATCH",body:JSON.stringify({name})});await refreshHub();}catch(e){hub("hubMessage").textContent=e.message;}},"rename");hubButton(actions,"Delete project",()=>deleteProject(x),"delete");}
    else hubButton(actions,"Fresh transcription from video",()=>reuseVideo(x.id),"reuse",!x.available);
  }
  updateHubControls();
}
async function refreshHub(){
  const request=++state.hubRequest;
  try{const [projects,videos]=await Promise.all([api("/api/projects"),api("/api/library")]);if(request!==state.hubRequest)return;if(!Array.isArray(projects)||!Array.isArray(videos))throw new Error("Unexpected library response");state.hubProjects=projects;state.hubVideos=videos;hub("hubMessage").textContent="Open a saved project or confirm source rights above to reuse a cached video.";renderHub();}
  catch(e){if(request===state.hubRequest)hub("hubMessage").textContent=`Could not load workspace: ${e.message}`;}
}
async function deleteProject(x){
  if(locked()||speakerBusy())return;
  if(!confirm(`Delete project "${x.name}" and its saved transcript, clip selections and edits? Source video and exported files will be kept. This cannot be undone in the app.`))return;
  state.starting=true;sourceControls();
  try{await api(`/api/projects/${x.job_id}`,{method:"DELETE"});if(state.currentJob?.job_id===x.job_id){if(state.pollTimer)clearInterval(state.pollTimer);state.pollTimer=null;state.selectedIds.clear();state.viewExported.clear();renderJob(null);}await loadRecentJobs();await refreshHub();taskToast("Project deleted; media and exports kept.");}
  catch(e){hub("hubMessage").textContent=e.message;}finally{state.starting=false;sourceControls();}
}
async function reuseVideo(id){
  if(locked()||speakerBusy()||!hub("rights").checked)return;
  state.starting=true;sourceControls();startMessage("STARTING ANALYSIS","Reusing cached video…");
  try{const job=await api(`/api/library/${id}/analyze`,{method:"POST",body:JSON.stringify(analysisOptions())});state.selectedIds.clear();state.viewExported.clear();renderJob(job);startPolling(job.job_id);refreshHub();}
  catch(e){showError(e.message);}finally{state.starting=false;sourceControls();}
}
hub("projectHub").addEventListener("toggle",()=>{if(hub("projectHub").open)refreshHub();});
hub("projectsView").onclick=()=>{state.hubMode="projects";renderHub();};
hub("libraryView").onclick=()=>{state.hubMode="library";renderHub();};
hub("hubSearch").oninput=renderHub;hub("hubStatus").onchange=renderHub;hub("hubRefresh").onclick=refreshHub;

const te=id=>document.getElementById(id);
let speakerCompletionKey="", toastTimer=null;
function taskToast(text){const el=te("taskToast");el.textContent=text;el.classList.remove("hidden");clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.add("hidden"),4500);}
function updateSpeakerPanel(job){
 const a=job?.speaker||{}, active=speakerBusy(job);te("speakerPanel").classList.toggle("hidden",!active);
 if(!active){
   if(a.status&&["done","skipped","error","cancelled"].includes(a.status)){
     const key=`${job?.job_id}:${a.status}:${a.finished_at||""}`;
     if(speakerCompletionKey!==key&&speakerCompletionKey.startsWith(`${job?.job_id}:active:`))taskToast(a.status==="done"?`Speaker identification complete · ${a.speakers??0} speakers`:a.stage||"Speaker task ended");
     speakerCompletionKey=key;
   }
   return;
 }
 speakerCompletionKey=`${job?.job_id}:active:${a.started_at||""}`;
 const now=Date.now()/1000, end=a.finished_at||now, delta=active?Math.max(0,now-(a.updated_at||now)):0;
 put("speakerStage",a.stage||a.status);put("speakerPercent",a.percent==null?(active?"Working…":a.status):`${a.percent}%`);
 const bar=te("speakerProgress");if(a.percent==null)bar.removeAttribute("value");else bar.value=a.percent;
 put("speakerDevice",a.device||"—");put("speakerProcessed",a.total==null?"—":`${a.completed||0} / ${a.total} steps`);
 put("speakerSpeed",a.speed!=null&&(!active||delta<30)?`${a.speed} ${a.speed_unit||"steps/s"}${active&&a.media_speed!=null?` · ~${a.media_speed}x stage-equivalent`:""}`:"—");
 put("speakerElapsed",fmtTime((a.stage_elapsed||0)+delta));put("speakerTotal",a.started_at?fmtTime(Math.max(0,end-a.started_at)):"—");
 put("speakerEta",active&&a.eta_seconds!=null&&delta<30?fmtTime(Math.max(0,a.eta_seconds-delta)):"—");
 put("speakerNote",a.error|| (a.status==="done"?`${a.speakers??0} speakers identified. Clip results preserved.`:active?"Separate task: review clips now; rendering and new jobs wait for the speaker worker or Skip. Progress and ETA refer to the current measured stage.":"Speaker task ended. Existing clips and transcript are preserved."));
}
setInterval(()=>{if(speakerBusy())updateSpeakerPanel(state.currentJob);},1000);
te("skipSpeaker").onclick=async()=>{if(!speakerBusy())return;try{const j=await api(`/api/jobs/${state.currentJob.job_id}/speakers/skip`,{method:"POST"});renderJob(j,true);startPolling(j.job_id);}catch(e){taskToast(e.message);}};
te("newProject").onclick=()=>{if(locked()||speakerBusy())return;state.exportStage=null;state.currentJob=null;state.selectedIds.clear();state.viewExported.clear();renderJob(null);clearPanels();message("READY","Choose a source video to begin.","ready",0);sourceControls();};
te("finalizeClips").onclick=()=>{if(!locked()&&!speakerBusy()&&state.currentJob?.clips.some(c=>c.status==="accepted")){state.exportStage=state.currentJob.job_id;renderJob(state.currentJob);}};
te("backReview").onclick=()=>{state.exportStage=null;renderJob(state.currentJob);};
te("finalSpeakers").onclick=async()=>{if(locked()||speakerBusy())return;state.starting=true;sourceControls();try{const j=await api(`/api/jobs/${state.currentJob.job_id}/speakers`,{method:"POST",body:JSON.stringify({num_speakers:te("finalSpeakerCount").value?Number(te("finalSpeakerCount").value):null})});renderJob(j,true);startPolling(j.job_id);}catch(e){alert(e.message);}finally{state.starting=false;sourceControls();}};
te("dockLogs").onclick=()=>te("logsToggle").click();
let resourcePending=false;
async function resourceSnapshot(){if(resourcePending||(!isBusy()&&!speakerBusy()&&!state.devBusy)){return;}resourcePending=true;try{const r=await api('/api/resources');const g=r.gpu?.devices?.[0];const ram=r.ram;te('resourceGpu').querySelector('small').textContent=g?`GPU ${g.utilization??'—'}%`:'GPU —';te('resourceGpu').title=g?`${g.name} · ${g.used_mib}/${g.total_mib} MiB VRAM`:'GPU telemetry unavailable';te('resourceRam').querySelector('small').textContent=ram?.available_gib!=null?`RAM ${ram.available_gib} GB free`:'RAM —';}catch{}finally{resourcePending=false;}}
setInterval(resourceSnapshot,5000);
setInterval(()=>{const job=state.currentJob;const start=speakerBusy()?job?.speaker?.started_at:isBusy()?job?.analysis?.started_at:null;te('dockElapsed').querySelector('small').textContent=start?fmtTime(Math.max(0,(speakerBusy()?Date.now()/1000:job?.analysis?.finished_at||Date.now()/1000)-start)):'—';},1000);
function syncCustomPrompt(){const on=te("customPromptEnabled").checked;te("customPromptField").classList.toggle("hidden",!on);te("resetPrompt").classList.toggle("hidden",!on);sourceControls();}
try{te("analysisPrompt").value=localStorage.getItem("clipforgeCustomPrompt")||"";te("customPromptEnabled").checked=localStorage.getItem("clipforgeCustomEnabled")==="true";}catch{}
te("customPromptEnabled").onchange=()=>{try{localStorage.setItem("clipforgeCustomEnabled",String(te("customPromptEnabled").checked));}catch{}syncCustomPrompt();};
te("analysisPrompt").oninput=()=>{try{localStorage.setItem("clipforgeCustomPrompt",te("analysisPrompt").value);}catch{}};
te("resetPrompt").onclick=()=>{te("analysisPrompt").value="";te("customPromptEnabled").checked=false;try{localStorage.removeItem("clipforgeCustomPrompt");localStorage.removeItem("clipforgeCustomEnabled");}catch{}syncCustomPrompt();};
te("speakerDiarization").onchange=sourceControls;syncCustomPrompt();
initSystem().finally(sourceControls); loadRecentJobs();
els.urlInput.addEventListener("input",sourceControls);
for(const id of ["rights"])document.getElementById(id).addEventListener("change",sourceControls);
sourceControls();
els.clipsGrid.addEventListener("click",e=>{if(locked()&&e.target.closest("a,button,input")){e.preventDefault();e.stopImmediatePropagation();}},true);

function applyPerformance(){
 const mode=document.getElementById("performance").value;
 document.getElementById("resolution").value=mode==="fast"?"720":"1080";
 document.getElementById("faceTracking").value=mode==="fast"?"off":mode==="quality"?"dynamic":"static";
 els.normalizeAudio.checked=mode!=="fast";
 els.layoutMode.value=mode==="fast"?"blur_bg":"auto";
 els.filterPreset.value=mode==="fast"?"none":"clean_vibrant";
 document.getElementById("subtleZoom").checked=false;
 document.getElementById("trimSilence").checked=false;
}
document.getElementById("performance").onchange=applyPerformance;


async function openCaptionEditor(job,clip){
  if(locked()||speakerBusy()||document.querySelector('.caption-dialog'))return;
  let draft;try{draft=await api(`/api/jobs/${job.job_id}/clips/${clip.id}/captions`);}catch(e){taskToast(e.message);return;}
  if(locked()||speakerBusy()||state.currentJob?.job_id!==job.job_id||document.querySelector('.caption-dialog'))return;
  const dialog=document.createElement('dialog');dialog.className='caption-dialog';
  dialog.innerHTML=`<header class="caption-dialog-head"><div><h2>Edit clip captions</h2><p class="panel-sub">Hindi, English or Hinglish in Roman letters. Times are relative to this clip.</p></div><button class="btn ghost sm cap-close" type="button">Close</button></header><div class="caption-dialog-content"><video class="caption-preview" controls preload="metadata"></video><p class="caption-current" aria-live="polite"></p><p class="panel-sub">Edit the text and time of each line, or remove it. Manual captions display as whole lines. Restore automatic captions to return to word highlighting.</p><div class="caption-cues"></div><button class="btn ghost cap-add" type="button">+ Add caption</button><p class="caption-error" role="alert"></p></div><footer class="caption-dialog-foot"><button class="btn ghost cap-restore" type="button">Restore automatic</button><button class="btn danger cap-clear" type="button">Remove all</button><button class="btn primary cap-save" type="button">Save captions</button></footer>`;
  const $=q=>dialog.querySelector(q),list=$('.caption-cues'),video=$('.caption-preview');video.src=job.video_stream_url;let duration=clip.end-clip.start;
  function relative(value){return Math.max(0,Math.min(duration,Math.round((value-clip.start)*1000)/1000));}
  function addRow(start,end,text){const row=document.createElement('div');row.className='caption-cue';row.innerHTML='<label>Start (s)<input class="cap-start" type="number" min="0" step="0.01"></label><label>End (s)<input class="cap-end" type="number" min="0" step="0.01"></label><label class="cap-text-label">Caption<textarea class="cap-text" maxlength="180" rows="2"></textarea></label><div class="cap-actions"><button type="button" class="btn ghost sm cap-seek">Preview</button><button type="button" class="btn danger sm cap-delete">Remove</button></div>';row.querySelector('.cap-start').value=start;row.querySelector('.cap-end').value=end;row.querySelector('.cap-text').value=text;row.querySelector('.cap-seek').onclick=()=>{video.currentTime=clip.start+Number(row.querySelector('.cap-start').value);video.play().catch(()=>{});};row.querySelector('.cap-delete').onclick=()=>row.remove();list.append(row);}
  for(const cue of draft)addRow(relative(cue.start),relative(cue.end),cue.word);
  video.addEventListener('loadedmetadata',()=>{video.currentTime=clip.start;});video.addEventListener('timeupdate',()=>{if(video.currentTime>=clip.end){video.pause();video.currentTime=clip.start;}const t=video.currentTime-clip.start;const r=[...list.children].find(x=>Number(x.querySelector('.cap-start').value)<=t&&t<Number(x.querySelector('.cap-end').value));$('.caption-current').textContent=r?r.querySelector('.cap-text').value:'';});
  $('.cap-add').onclick=()=>{const last=list.lastElementChild;let s=last?Number(last.querySelector('.cap-end').value):0;if(s>=duration)s=Math.max(0,duration-2);addRow(s,Math.min(duration,s+2),'');list.lastElementChild.querySelector('.cap-text').focus();};
  let saving=false;async function save(value){if(saving)return;if(locked()||speakerBusy()||state.currentJob?.job_id!==job.job_id){$('.caption-error').textContent='Finish the current task before saving.';return;}saving=true;dialog.querySelectorAll('button').forEach(b=>b.disabled=true);try{const updated=await api(`/api/jobs/${job.job_id}/clips/${clip.id}`,{method:'PATCH',body:JSON.stringify({caption_overrides:value})});const current=state.currentJob.clips.find(c=>c.id===clip.id);if(current)Object.assign(current,updated);state.viewExported.delete(clip.id);dialog.close();renderJob(state.currentJob);taskToast('Caption changes saved. Render again to apply.');}catch(e){$('.caption-error').textContent=e.message;}finally{saving=false;dialog.querySelectorAll('button').forEach(b=>b.disabled=false);}}
  $('.cap-save').onclick=()=>{try{const cues=[...list.children].map(r=>{const startField=r.querySelector('.cap-start'),endField=r.querySelector('.cap-end'),start=startField.value===""?NaN:Number(startField.value),end=endField.value===""?NaN:Number(endField.value),word=r.querySelector('.cap-text').value.trim();if(!word||!Number.isFinite(start)||!Number.isFinite(end)||start<0||end>duration+.0001||end-start<.06)throw Error('Each line needs text and a valid start/end inside the clip.');return {word,start:Math.max(clip.start,clip.start+start),end:Math.min(clip.end,clip.start+end)};}).sort((a,b)=>a.start-b.start);for(let i=1;i<cues.length;i++)if(cues[i].start<cues[i-1].end)throw Error('Caption lines cannot overlap.');save(cues);}catch(e){$('.caption-error').textContent=e.message;}};
  $('.cap-clear').onclick=()=>{if(confirm('Remove all captions from this clip? You can restore automatic captions later.'))save([]);};$('.cap-restore').onclick=()=>save(null);$('.cap-close').onclick=()=>dialog.close();dialog.addEventListener('cancel',e=>{if(saving)e.preventDefault();});dialog.addEventListener('close',()=>{video.pause();dialog.remove();});document.body.append(dialog);dialog.showModal();
}
