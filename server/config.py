"""Environment-driven settings. All tunables live here so experiments are one-line changes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    elevenlabs_api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))
    elevenlabs_voice_id: str = field(default_factory=lambda: os.getenv("ELEVENLABS_VOICE_ID", ""))
    deepseek_api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))

    decider: str = field(default_factory=lambda: os.getenv("DECIDER", "deepseek"))
    decider_model: str = field(default_factory=lambda: os.getenv("DECIDER_MODEL", "deepseek-flash"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-flash"))
    stt_model: str = field(default_factory=lambda: os.getenv("STT_MODEL", "scribe_v2_realtime"))
    tts_model: str = field(default_factory=lambda: os.getenv("TTS_MODEL", "eleven_flash_v2_5"))

    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    ollama_decider_model: str = field(default_factory=lambda: os.getenv("OLLAMA_DECIDER_MODEL", "pplx-decider-flash"))

    # Policy: lean towards yielding.
    yield_threshold: float = field(default_factory=lambda: _f("YIELD_THRESHOLD", 0.35))
    safety_net_ms: int = field(default_factory=lambda: _i("SAFETY_NET_MS", 2000))
    decider_timeout_ms: int = field(default_factory=lambda: _i("DECIDER_TIMEOUT_MS", 1800))
    decider_debounce_ms: int = field(default_factory=lambda: _i("DECIDER_DEBOUNCE_MS", 120))

    # Audio formats
    mic_sample_rate: int = 16000
    tts_sample_rate: int = 24000

    log_dir: Path = ROOT / "logs"

    def missing(self) -> list[str]:
        req = {
            "ELEVENLABS_API_KEY": self.elevenlabs_api_key,
            "ELEVENLABS_VOICE_ID": self.elevenlabs_voice_id,
            "DEEPSEEK_API_KEY": self.deepseek_api_key,
        }
        return [k for k, v in req.items() if not v]


settings = Settings()
