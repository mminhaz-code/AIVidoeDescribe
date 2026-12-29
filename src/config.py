from __future__ import annotations

import os
from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field


class OpenRouterConfig(BaseModel):
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    request_delay_sec: float = 5.0
    bad_request_retries: int = 1
    cache_enabled: bool = True
    cache_dir: str = ".llm_cache"


class PromptsConfig(BaseModel):
    video_describe_system: str = "prompts/video_describe_system.txt"
    video_describe_user: str = "prompts/video_describe_user.txt"
    face_vlm_fallback: str = "prompts/face_vlm_fallback.txt"
    consolidate_system: str = "prompts/consolidate_system.txt"
    qa_system: str = "prompts/qa_system.txt"


class VideoDescribeConfig(BaseModel):
    model: str = "google/gemma-4-26b-a4b-it:free"
    input_mode: str = "grid"  # "grid", "frames", or "video"
    chunk_duration_sec: int = Field(default=30, ge=5, le=300)
    fps: float = Field(default=0.2, gt=0)
    max_width: int = Field(default=384, ge=128)
    crf: int = Field(default=34, ge=18, le=45)
    jpeg_qscale: int = Field(default=8, ge=2, le=31)
    grid_cols: int = Field(default=3, ge=1, le=6)
    grid_rows: int = Field(default=2, ge=1, le=6)
    tile_width: int = Field(default=256, ge=128, le=640)
    jpeg_quality: int = Field(default=75, ge=30, le=95)
    skip_static_chunks: bool = True
    static_scene_threshold: float = Field(default=4.5, ge=0.0)
    frame_diff_threshold: float = Field(default=4.5, ge=0.0)
    min_blur_variance: float = Field(default=25.0, ge=0.0)
    strip_audio: bool = True
    temperature: float = 0.2
    pass_prev_summary_context: bool = True


class InsightFaceConfig(BaseModel):
    model_pack: str = "buffalo_l"
    det_size: List[int] = Field(default_factory=lambda: [640, 640])
    providers: List[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    high_confidence_threshold: float = 0.45
    low_confidence_threshold: float = 0.30


class VlmFallbackConfig(BaseModel):
    enabled: bool = True
    model: str = "google/gemma-4-31b-it:free"
    temperature: float = 0.1
    max_fallback_calls_per_run: int = 20
    max_reference_people: int = 10


class FaceRecognitionConfig(BaseModel):
    sample_interval_sec: int = Field(default=30, ge=1)
    known_faces_dir: str = "known_faces"
    insightface: InsightFaceConfig = Field(default_factory=InsightFaceConfig)
    vlm_fallback: VlmFallbackConfig = Field(default_factory=VlmFallbackConfig)


class ConsolidationConfig(BaseModel):
    model: str = "nvidia/nemotron-3.5-lightning:free"
    window_minutes: int = Field(default=5, ge=1)
    max_compacted_minutes: int = Field(default=30, ge=5)
    temperature: float = 0.2
    never_compact_tags: List[str] = Field(
        default_factory=lambda: [
            "medication",
            "person_arrived",
            "person_left",
            "safety_event",
        ]
    )


class QaConfig(BaseModel):
    model: str = "nvidia/nemotron-3.5-lightning:free"
    temperature: float = 0.1


class AppConfig(BaseModel):
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)
    video_describe: VideoDescribeConfig = Field(default_factory=VideoDescribeConfig)
    face_recognition: FaceRecognitionConfig = Field(default_factory=FaceRecognitionConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    qa: QaConfig = Field(default_factory=QaConfig)


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = AppConfig.model_validate(raw)

    # Optional .env overrides for model selection
    if env_val := os.environ.get("VIDEO_DESCRIBE_MODEL", "").strip():
        cfg.video_describe.model = env_val
    if env_val := os.environ.get("FACE_VLM_MODEL", "").strip():
        cfg.face_recognition.vlm_fallback.model = env_val
    if env_val := os.environ.get("CONSOLIDATION_MODEL", "").strip():
        cfg.consolidation.model = env_val
    if env_val := os.environ.get("QA_MODEL", "").strip():
        cfg.qa.model = env_val

    return cfg
