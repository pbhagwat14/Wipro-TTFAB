from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Gemini / VLM
    gemini_api_key: str = ""
    gemini_vertex_express: str = "false"  # "true" | "false"
    gemini_model: str = "gemini-3.5-flash-lite"
    vlm_provider: str = "gemini"  # "gemini" | "openai_compat" | "mock"
    openai_base_url: str = "http://127.0.0.1:8001/v1"
    openai_api_key: str = "local"
    openai_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    max_history_turns: int = 8

    # Local ASR (used for openai_compat GPU VLM, or optionally with Gemini)
    asr_provider: str = "auto"  # "auto" | "faster_whisper" | "none"
    asr_model: str = "base.en"
    asr_device: str = "auto"  # "auto" | "cuda" | "cpu"
    asr_for_gemini: bool = False

    # Audio & VAD (Phase 1)
    sample_rate: int = 16000
    vad_chunk_samples: int = 512  # 32ms at 16kHz (Silero standard)
    vad_threshold: float = 0.5
    vad_silence_ms: int = 240
    vad_min_speech_ms: int = 160
    vad_pre_roll_ms: int = 220
    barge_in_min_speech_ms: int = 96

    # Visual Buffer (Phase 2)
    visual_buffer_max_frames: int = 12
    visual_diff_threshold: float = 0.06
    visual_heartbeat_sec: float = 3.0
    visual_max_keyframes: int = 4
    visual_target_width: int = 512
    visual_jpeg_quality: int = 75

    # Streaming TTS (Phase 3)
    tts_provider: str = "piper"  # "piper" | "mock"
    piper_voice: str = "en_US-lessac-medium"
    models_dir: Path = Path("models")
    tts_first_chunk_min_words: int = 2
    tts_first_chunk_max_words: int = 4

    @property
    def use_vertex_express(self) -> bool:
        return self.gemini_vertex_express.strip().lower() == "true"


settings = Settings()
