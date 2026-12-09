"""DeepSeek streaming chat (OpenAI-compatible), thinking disabled for latency, plus a sentence
chunker so TTS can start on the first clause."""

from __future__ import annotations

import re
from typing import AsyncIterator

from openai import AsyncOpenAI


class DeepSeekLLM:
    def __init__(self, settings):
        self.model = settings.llm_model
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(api_key=self.settings.deepseek_api_key, base_url=self.settings.deepseek_base_url)
        return self._client

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            temperature=0.7,
            max_tokens=400,
            extra_body={"thinking": {"type": "disabled"}},
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


_SENTENCE_END = re.compile(r"([.!?]+[\"')\]]*)(\s+)")
_CLAUSE_END = re.compile(r"([,;:]+)(\s+)")


class SentenceChunker:
    """Emit sentence-sized pieces. The first piece may be cut at a clause boundary to get audio
    started sooner; later ones wait for full sentences (better prosody)."""

    def __init__(self, first_min_chars: int = 25, max_chars: int = 220):
        self.buf = ""
        self.first = True
        self.first_min_chars = first_min_chars
        self.max_chars = max_chars

    def push(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            m = _SENTENCE_END.search(self.buf)
            if not m and self.first and len(self.buf) >= self.first_min_chars:
                m = _CLAUSE_END.search(self.buf, self.first_min_chars // 2)
            if not m and len(self.buf) >= self.max_chars:
                cut = self.buf.rfind(" ", 0, self.max_chars)
                if cut > 0:
                    out.append(self.buf[:cut + 1])
                    self.buf = self.buf[cut + 1:]
                    self.first = False
                    continue
            if not m:
                break
            end = m.end()
            out.append(self.buf[:end])
            self.buf = self.buf[end:]
            self.first = False
        return [s for s in out if s.strip()]

    def flush(self) -> list[str]:
        rest, self.buf = self.buf, ""
        return [rest] if rest.strip() else []
