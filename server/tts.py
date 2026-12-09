"""ElevenLabs streaming TTS over the multi-context WebSocket (not ElevenLabs Agents, which would
run its own turn-taking). One context per agent turn; PCM output so the browser can stop at an
exact sample; alignment on so we know word boundaries and what was actually spoken."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Awaitable, Callable
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import ClientConnection, connect

log = logging.getLogger("tts")

VOICE_SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True, "speed": 1.0}

AudioCb = Callable[[str, bytes, dict | None], Awaitable[None]]
FinalCb = Callable[[str], Awaitable[None]]


class ElevenLabsTTS:
    def __init__(self, settings, on_audio: AudioCb, on_final: FinalCb):
        self.settings = settings
        self.on_audio = on_audio
        self.on_final = on_final
        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    def _url(self) -> str:
        q = urlencode({
            "model_id": self.settings.tts_model,
            "output_format": f"pcm_{self.settings.tts_sample_rate}",
            "sync_alignment": "true",
            "inactivity_timeout": 180,
        })
        return f"wss://api.elevenlabs.io/v1/text-to-speech/{self.settings.elevenlabs_voice_id}/multi-stream-input?{q}"

    async def ensure_connected(self) -> None:
        async with self._lock:
            if self._ws is not None and self._recv_task is not None and not self._recv_task.done():
                return
            self._ws = await connect(
                self._url(),
                additional_headers={"xi-api-key": self.settings.elevenlabs_api_key},
                max_size=None,
                ping_interval=20,
            )
            self._recv_task = asyncio.create_task(self._recv_loop())

    async def _send(self, msg: dict) -> None:
        await self.ensure_connected()
        assert self._ws is not None
        await self._ws.send(json.dumps(msg))

    async def open_context(self, context_id: str) -> None:
        await self._send({"text": " ", "context_id": context_id, "voice_settings": VOICE_SETTINGS})

    async def send_text(self, context_id: str, text: str, flush: bool = True) -> None:
        if not text.endswith(" "):
            text += " "
        await self._send({"text": text, "context_id": context_id, "flush": flush})

    async def end_context(self, context_id: str) -> None:
        """Finished sending text: flush whatever is buffered, then close so isFinal arrives."""
        await self._send({"text": "", "context_id": context_id, "flush": True})
        await self._send({"context_id": context_id, "close_context": True})

    async def cancel_context(self, context_id: str) -> None:
        """Stop generating. Audio already in flight is dropped by the session (by context id),
        and the browser stops playback itself at the next word boundary."""
        try:
            await self._send({"context_id": context_id, "close_context": True})
        except Exception as e:
            log.warning("cancel_context failed: %s", e)

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                ctx = msg.get("contextId") or msg.get("context_id") or ""
                if msg.get("audio"):
                    pcm = base64.b64decode(msg["audio"])
                    await self.on_audio(ctx, pcm, msg.get("alignment"))
                if msg.get("isFinal") or msg.get("is_final"):
                    await self.on_final(ctx)
                if msg.get("error"):
                    log.warning("tts error: %s", msg)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("tts recv loop ended: %s", e)
        finally:
            self._ws = None

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"close_socket": True}))
                await self._ws.close()
            except Exception:
                pass
        if self._recv_task:
            self._recv_task.cancel()
        self._ws = None


async def synthesize_pcm(settings, text: str) -> bytes:
    """One-shot HTTP synthesis (used to pre-render acknowledgment clips)."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{settings.elevenlabs_voice_id}"
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            url,
            params={"output_format": f"pcm_{settings.tts_sample_rate}"},
            headers={"xi-api-key": settings.elevenlabs_api_key},
            json={"text": text, "model_id": settings.tts_model, "voice_settings": VOICE_SETTINGS},
        )
        if not r.is_success:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r.content
