"""Pre-rendered acknowledgment clips played the instant the agent yields to an interruption.
They make the yield sound human and hide LLM latency.

Credits matter: clips are rendered lazily when the first real call starts (never at server
startup) and cached on disk per voice + model, so each clip is paid for once."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import random

from .config import ROOT
from .tts import synthesize_pcm

log = logging.getLogger("fillers")

ACKS = ["Oh, sure—", "Oh, right—", "Sure—", "Mm, okay—"]
CACHE_DIR = ROOT / ".cache" / "fillers"


def _cache_path(settings, text: str):
    key = f"{settings.elevenlabs_voice_id}|{settings.tts_model}|{settings.tts_sample_rate}|{text}"
    return CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.pcm"


class Fillers:
    def __init__(self):
        self.clips: list[tuple[str, bytes]] = []
        self._loaded = False
        self._lock = asyncio.Lock()

    async def ensure_loaded(self, settings) -> None:
        async with self._lock:
            if self._loaded:
                return
            await self._load(settings)
            self._loaded = True

    async def _load(self, settings) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        async def one(text: str):
            path = _cache_path(settings, text)
            try:
                if path.exists():
                    pcm = path.read_bytes()
                else:
                    pcm = await synthesize_pcm(settings, text)
                    path.write_bytes(pcm)
                self.clips.append((text, pcm))
            except Exception as e:
                log.warning("failed to render filler %r: %s", text, e)

        await asyncio.gather(*(one(t) for t in ACKS))
        if not self.clips:
            log.error("no acknowledgment clips rendered: TTS is not working with ELEVENLABS_VOICE_ID / TTS_MODEL "
                      "(see warnings above); yields will have no acknowledgment")
        log.info("fillers ready: %d", len(self.clips))

    def pick(self) -> tuple[str, bytes] | None:
        return random.choice(self.clips) if self.clips else None


fillers = Fillers()
