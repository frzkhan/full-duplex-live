"""Overlap classifier on DeepSeek Flash using first-token logprobs.

Labels are single letters so the first output token carries the whole decision and
`top_logprobs` gives a probability for every option. The static prompt goes first so
DeepSeek's automatic prefix cache can serve it; only the short state varies per call.
If logprobs are unavailable, falls back to the hard label (one-hot).
"""

from __future__ import annotations

import math
import time

import httpx

from ..policy import LABELS
from .base import DeciderResult, normalize_probs, one_hot

LETTER_TO_LABEL = {"A": "backchannel", "B": "needs_response", "C": "correction", "D": "noise"}

INSTRUCTIONS = """You classify what a user said WHILE a voice assistant was still talking. Decide whether the assistant should keep talking or stop and respond.

Answer with exactly one letter:
A = backchannel: listener feedback that does not need a reply; the user wants the assistant to continue. e.g. "okay", "right", "mm-hmm", "I see", "got it", "yeah", "makes sense", "sure"
B = needs_response: a question, request, objection, new information, or anything the assistant should stop and answer. e.g. "how much is that?", "hold on, can you tell me the address", "can you repeat that", "okay but what about the price"
C = correction: the user is correcting the assistant or saying it misunderstood. e.g. "no, I said Tuesday", "not Boston, Austin", "that's not what I asked"
D = noise: not addressed to the assistant: coughs, background talk, fragments with no meaning, transcription garbage.

If unsure between A and B, choose B. A backchannel followed by more content ("yeah, but...", "okay so how...") is B.

Examples:
Assistant: "The plan includes unlimited calls and"  User: "okay"  -> A
Assistant: "You can pick it up from the branch on"  User: "which branch?"  -> B
Assistant: "Your appointment is on Tuesday at"  User: "no, Wednesday"  -> C
Assistant: "The total comes to fifty dollars"  User: "mm-hmm"  -> A
Assistant: "We deliver within three days to"  User: "right, but do you ship to Canada?"  -> B
Assistant: "First, open the settings and"  User: "[cough] uh"  -> D
Assistant: "So the main difference is"  User: "I see, okay"  -> A
Assistant: "Your flight to Boston leaves at"  User: "not Boston, Austin"  -> C"""


def _state(agent_sentence: str, user_text: str) -> str:
    agent_sentence = agent_sentence.strip()[-300:]
    user_text = user_text.strip()[-300:]
    return f'Assistant: "{agent_sentence}"  User: "{user_text}"  ->'


class DeepSeekDecider:
    name = "deepseek"

    def __init__(self, settings):
        self.model = settings.decider_model
        self.timeout_s = settings.decider_timeout_ms / 1000.0
        self._client = httpx.AsyncClient(
            base_url=settings.deepseek_base_url,
            headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
            http2=False,
            timeout=httpx.Timeout(10.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
        )
        self.logprobs_supported = True

    def _body(self, agent_sentence: str, user_text: str) -> dict:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": _state(agent_sentence, user_text)},
            ],
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": 1,
            "stream": False,
        }
        if self.logprobs_supported:
            body["logprobs"] = True
            body["top_logprobs"] = 20
        return body

    async def classify(self, agent_sentence: str, user_text: str) -> DeciderResult:
        t0 = time.perf_counter()
        resp = await self._client.post("/chat/completions", json=self._body(agent_sentence, user_text))
        if resp.status_code == 400 and self.logprobs_supported and "logprob" in resp.text.lower():
            self.logprobs_supported = False
            resp = await self._client.post("/chat/completions", json=self._body(agent_sentence, user_text))
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        meta = {
            "cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "raw": (choice.get("message") or {}).get("content"),
        }
        probs = _probs_from_logprobs(choice.get("logprobs"))
        if probs is not None:
            return DeciderResult(probs, latency_ms, meta=meta)
        letter = ((choice.get("message") or {}).get("content") or "").strip()[:1].upper()
        # Unparseable output -> needs_response (lean towards yielding).
        label = LETTER_TO_LABEL.get(letter, "needs_response")
        return DeciderResult(one_hot(label), latency_ms, hard_label_only=True, meta=meta)

    async def warmup(self) -> None:
        """Open the TCP/TLS connection and seed the prefix cache."""
        try:
            await self.classify("Hello, how can I help you today?", "okay")
        except Exception:
            pass

    async def aclose(self) -> None:
        await self._client.aclose()


def _probs_from_logprobs(logprobs: dict | None) -> dict[str, float] | None:
    if not logprobs:
        return None
    content = logprobs.get("content") or []
    if not content:
        return None
    first = content[0]
    candidates = list(first.get("top_logprobs") or [])
    if not candidates and "token" in first:
        candidates = [first]
    raw: dict[str, float] = {k: 0.0 for k in LABELS}
    found = False
    for cand in candidates:
        tok = (cand.get("token") or "").strip().upper()
        lp = cand.get("logprob")
        if lp is None or lp <= -9999 or not tok:
            continue
        label = LETTER_TO_LABEL.get(tok[0]) if len(tok) == 1 else None
        if label is None:
            continue
        raw[label] += math.exp(lp)  # merge variants like "A" and " A"
        found = True
    return normalize_probs(raw) if found else None
