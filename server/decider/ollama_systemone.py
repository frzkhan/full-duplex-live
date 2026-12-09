"""Local decision model via Ollama's System One endpoint (e.g. pplx-decider-flash).

Not used by default (DECIDER=deepseek). Kept so a local decision model is a one-line switch:
    DECIDER=ollama  OLLAMA_DECIDER_MODEL=pplx-decider-flash
Uses the per-option `probabilities`, never `confidence` (which is distribution sharpness,
not the probability the answer is correct).
"""

from __future__ import annotations

import time

import httpx

from .base import DeciderResult, normalize_probs

QUESTION = {
    "type": "choice",
    "instructions": (
        "The user spoke while the assistant was still talking. Should the assistant keep talking "
        "or stop and respond? If unsure between backchannel and needs_response, prefer needs_response."
    ),
    "criteria": {
        "backchannel": "Listener feedback (okay, right, yeah, mm-hmm, I see); no reply needed",
        "needs_response": "A question, request, objection or new information the assistant must answer",
        "correction": "The user corrects the assistant or says it misunderstood",
        "noise": "Not addressed to the assistant: coughs, background talk, garbage",
    },
}


class OllamaSystemOneDecider:
    name = "ollama"

    def __init__(self, settings):
        self.model = settings.ollama_decider_model
        self._client = httpx.AsyncClient(base_url=settings.ollama_url, timeout=httpx.Timeout(10.0))

    async def classify(self, agent_sentence: str, user_text: str) -> DeciderResult:
        t0 = time.perf_counter()
        resp = await self._client.post(
            "/v1/systemone",
            json={
                "model": self.model,
                "state": {"assistant_saying": agent_sentence[-300:], "user_said": user_text[-300:]},
                "questions": {"overlap": QUESTION},
                "keep_alive": -1,  # keep loaded; a cold load ruins latency
            },
        )
        resp.raise_for_status()
        ans = resp.json()["answers"]["overlap"]
        return DeciderResult(
            normalize_probs(ans.get("probabilities") or {ans["choice"]: 1.0}),
            (time.perf_counter() - t0) * 1000,
            meta={"confidence": ans.get("confidence")},
        )

    async def warmup(self) -> None:
        try:
            await self.classify("Hello, how can I help?", "okay")
        except Exception:
            pass

    async def aclose(self) -> None:
        await self._client.aclose()
