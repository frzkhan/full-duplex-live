from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..policy import LABELS


@dataclass
class DeciderResult:
    probs: dict[str, float]          # normalized over LABELS
    latency_ms: float
    hard_label_only: bool = False    # True when the backend couldn't give probabilities
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return max(self.probs, key=self.probs.get)


class Decider(Protocol):
    name: str

    async def classify(self, agent_sentence: str, user_text: str) -> DeciderResult: ...

    async def warmup(self) -> None: ...

    async def aclose(self) -> None: ...


def normalize_probs(raw: dict[str, float]) -> dict[str, float]:
    total = sum(raw.get(k, 0.0) for k in LABELS)
    if total <= 0:
        # Nothing usable: uniform, which the policy reads as p_yield=0.5 -> yields (lean yield).
        return {k: 1.0 / len(LABELS) for k in LABELS}
    return {k: raw.get(k, 0.0) / total for k in LABELS}


def one_hot(label: str) -> dict[str, float]:
    return {k: (1.0 if k == label else 0.0) for k in LABELS}


def make_decider(settings) -> Decider:
    if settings.decider == "ollama":
        from .ollama_systemone import OllamaSystemOneDecider

        return OllamaSystemOneDecider(settings)
    from .deepseek import DeepSeekDecider

    return DeepSeekDecider(settings)
