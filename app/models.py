from __future__ import annotations
from enum import Enum
from typing import Optional, Literal
from pydantic import BaseModel, Field, model_validator

class ClipStatus(str, Enum):
    pending = 'pending'
    accepted = 'accepted'
    ignored = 'ignored'

class LayoutMode(str, Enum):
    auto = 'auto'
    smart_crop = 'smart_crop'
    blur_bg = 'blur_bg'
    split_cam = 'split_cam'

class WordTiming(BaseModel):
    word: str
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    probability: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)

class ClipCandidate(BaseModel):
    id: str
    index: int
    start: float
    end: float
    duration: float
    score: int = Field(ge=0, le=100)
    heatmap_score: float = 0.0
    energy_score: float = 0.0
    hook_score: float = 0.0
    semantic_score: Optional[int] = None
    signals: list[str] = Field(default_factory=list)
    title_idea: str = ''
    hook_text: str = ''
    transcript_preview: str = ''
    words: list[WordTiming] = Field(default_factory=list)
    # None = automatic; [] = explicitly no captions; nonempty = timed manual cues.
    caption_overrides: Optional[list[WordTiming]] = None
    status: ClipStatus = ClipStatus.pending
    preview_url: Optional[str] = None
    export_path: Optional[str] = None
    export_url: Optional[str] = None
    # Immutable discovery snapshot and successful encoder inputs (optional for old projects).
    quality_review: Optional[dict] = None
    discovery_snapshot: Optional[dict] = None
    render_details: Optional[dict] = None
    render_status: str = 'idle'
    render_error: Optional[str] = None
    render_progress: int = 0
    render_stage: str = ''
    encoder_used: str = ''
    encode_speed: float = 0
    eta_seconds: Optional[float] = None
    stage_times: dict = Field(default_factory=dict)
    published_id: Optional[str] = None
    metrics: dict = Field(default_factory=dict)

class AnalyzeRequest(BaseModel):
    pipeline: Literal['legacy','ai_first'] = 'legacy'
    url: str = Field(default='', max_length=2048)
    content_type: Literal['auto','podcast','comedy','gaming'] = 'auto'
    max_clips: int = Field(default=10, ge=1, le=25)
    min_duration: float = Field(default=18, ge=8, le=60, allow_inf_nan=False)
    max_duration: float = Field(default=56, ge=8, le=180, allow_inf_nan=False)
    source_resolution: Literal[480,720,1080] = 720
    fresh_transcription: bool = False
    reuse_worker_cache: bool = False
    analysis_mode: Literal['fast','full'] = 'fast'
    use_whisper: bool = True
    whisper_model: Literal['hinglish-apex','large-v3-turbo'] = 'hinglish-apex'
    use_semantic: bool = True
    ai_discovery: bool = False
    analysis_prompt: str = Field(default="", max_length=1000)
    visual_model: str = Field(default="", max_length=100)
    speaker_diarization: bool = False
    num_speakers: Optional[int] = Field(default=None,ge=1,le=20)
    authorized: bool = False
    @model_validator(mode='after')
    def durations(self):
        if self.pipeline == 'ai_first':
            if 'min_duration' not in self.model_fields_set: self.min_duration=8
            if 'max_duration' not in self.model_fields_set: self.max_duration=120
        if self.max_duration < self.min_duration:
            raise ValueError('Maximum duration must be at least minimum duration')
        if self.pipeline == 'ai_first':
            self.use_whisper=True; self.ai_discovery=True; self.use_semantic=True; self.speaker_diarization=False; self.content_type='auto'
        if self.ai_discovery and self.use_whisper:
            self.analysis_mode = "full"
        return self

class ClipUpdateRequest(BaseModel):
    status: Optional[ClipStatus] = None
    start: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    end: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    title_idea: Optional[str] = Field(default=None, max_length=100)
    hook_text: Optional[str] = Field(default=None, max_length=120)
    caption_overrides: Optional[list[WordTiming]] = Field(default=None, max_length=1000)

class BatchStatusRequest(BaseModel):
    clip_ids: list[str] = Field(max_length=10000)
    status: ClipStatus

class RenderSettings(BaseModel):
    layout: LayoutMode = LayoutMode.auto
    filter_preset: Literal['clean_vibrant','podcast_crisp','cinematic','gaming_neon','none'] = 'clean_vibrant'
    burn_captions: bool = True
    caption_style: Literal['hormozi','clean','minimal'] = 'clean'
    show_hook_banner: bool = False # retained only for old API clients; never rendered
    normalize_audio: bool = True
    trim_silence: bool = False
    dynamic_crop: bool = True
    subtle_zoom: bool = False
    use_nvenc: bool = True
    fps: Literal[24,25,30,50,60] = 30
    performance: Literal['fast','balanced','quality'] = 'balanced'
    resolution: Literal[720,1080] = 1080
    encoder: Literal['auto','cpu','intel','nvidia'] = 'auto'
    face_tracking: Literal['off','static','dynamic'] = 'static'

class RenderRequest(BaseModel):
    clip_ids: Optional[list[str]] = Field(default=None, max_length=10000)
    settings: RenderSettings = Field(default_factory=RenderSettings)

class VideoJob(BaseModel):
    pipeline: Literal['legacy','ai_first'] = 'legacy'
    topics: list[dict] = Field(default_factory=list)
    ai_category: str = ""
    ai_failed_batches: int = 0
    ai_model_used: Optional[str] = None
    ai_proposals: Optional[list[dict]] = None
    ai_profile: dict = Field(default_factory=dict)
    story_coverage: list[dict] = Field(default_factory=list)
    analysis_source_job: Optional[str] = None
    fresh_transcription: bool = False
    transcript_quality: dict = Field(default_factory=dict)
    visual_model: str = ""
    report_ready: bool = False
    report_error: Optional[str] = None
    job_id: str
    url: str
    video_id: str
    title: str
    channel: str = ''
    duration: float = 0.0
    thumbnail: str = ''
    content_type: str = 'auto'
    video_path: Optional[str] = None
    video_stream_url: Optional[str] = None
    has_heatmap: bool = False
    status: str = 'queued'
    progress: int = 0
    message: str = ''
    error: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    whisper_model: str = 'hinglish-apex'
    use_whisper: bool = True
    analysis_mode: Literal['fast','full'] = 'full'
    analysis: dict = Field(default_factory=dict)
    ai_discovery: bool = False
    analysis_prompt: str = ""
    speaker_diarization: bool = False
    speaker: dict = Field(default_factory=dict)
    num_speakers: Optional[int] = Field(default=None,ge=1,le=20)
    asr_device: str = ""
    transcript_ranges: list[tuple[float,float]] = Field(default_factory=list)
    full_transcript_ready: bool = False
    authorized: bool = False
    source_resolution: Optional[int] = None
    transfer: dict = Field(default_factory=dict)
    clips: list[ClipCandidate] = Field(default_factory=list)
