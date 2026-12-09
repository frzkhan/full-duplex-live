"""ElevenLabs Scribe realtime STT client (server-side; the API key never reaches the browser)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from typing import Awaitable, Callable
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect

log = logging.getLogger("stt")

URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"


def build_url(settings) -> str:
    params: list[tuple[str, str]] = [
        ("model_id", settings.stt_model),
        ("audio_format", f"pcm_{settings.mic_sample_rate}"),
        ("commit_strategy", "vad"),
        ("vad_silence_threshold_secs", os.getenv("STT_VAD_SILENCE_SECS", "0.6")),
        ("language_code", os.getenv("STT_LANGUAGE_CODE", "en")),
    ]
    return f"{URL}?{urlencode(params)}"


class ScribeClient:
    def __init__(
        self,
        settings,
        on_partial: Callable[[str], Awaitable[None]],
        on_commit: Callable[[str, str | None], Awaitable[None]],
        on_error: Callable[[str], Awaitable[None]],
    ):
        self.settings = settings
        self.on_partial = on_partial
        self.on_commit = on_commit
        self.on_error = on_error
        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task | None = None
        self._buf = bytearray()
        # ~100 ms per message keeps overhead low without hurting partial latency much.
        self._flush_bytes = settings.mic_sample_rate * 2 // 10

    async def connect(self) -> None:
        self._ws = await connect(
            build_url(self.settings),
            additional_headers={"xi-api-key": self.settings.elevenlabs_api_key},
            max_size=None,
            ping_interval=20,
        )
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def send_audio(self, pcm: bytes) -> None:
        self._buf.extend(pcm)
        if len(self._buf) < self._flush_bytes or self._ws is None:
            return
        chunk = bytes(self._buf)
        self._buf.clear()
        msg = {
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(chunk).decode(),
            "commit": False,
            "sample_rate": self.settings.mic_sample_rate,
        }
        try:
            await self._ws.send(json.dumps(msg))
        except Exception as e:  # connection dropped: reconnect on next chunk
            log.warning("stt send failed: %s; reconnecting", e)
            await self._reconnect()

    async def _reconnect(self) -> None:
        await self.close()
        try:
            await self.connect()
        except Exception as e:
            await self.on_error(f"STT reconnect failed: {e}")

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                mt = msg.get("message_type")
                if mt == "partial_transcript":
                    await self.on_partial(msg.get("text", ""))
                elif mt == "committed_transcript":
                    # include_timestamps is off, so this is the only commit message per segment.
                    await self.on_commit(msg.get("text", ""), msg.get("language_code"))
                elif mt == "session_started":
                    log.info("stt session %s config=%s", msg.get("session_id"), msg.get("config"))
                elif "error" in msg or mt in ("error", "auth_error", "invalid_request", "input_error"):
                    await self.on_error(f"STT {mt}: {msg.get('error')}")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("stt recv loop ended: %s", e)

    async def close(self) -> None:
        if self._recv_task:
            self._recv_task.cancel()
            self._recv_task = None
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
