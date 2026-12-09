"""Pure yield/continue policy. Lean towards yielding: talking over the user is worse than an
occasional unnecessary stop."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .backchannel import FastPath

LABELS = ("backchannel", "needs_response", "correction", "noise")
YIELD_LABELS = ("needs_response", "correction")


class Action(str, Enum):
    CONTINUE = "continue"   # keep speaking; keep re-evaluating as the partial grows
    YIELD = "yield"         # stop at the next word boundary
    WAIT = "wait"           # nothing decisive yet (e.g. decider still in flight)


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    yield_prob: float | None = None


def yield_probability(probs: dict[str, float]) -> float:
    return sum(probs.get(k, 0.0) for k in YIELD_LABELS)


def decide(
    *,
    fast_path: FastPath,
    probs: dict[str, float] | None,
    speech_ms: float,
    decider_failed: bool,
    word_count: int,
    threshold: float,
    safety_net_ms: float,
) -> Decision:
    """Decide what to do with the user's current overlapping speech.

    - speech_ms: continuous user speech (from VAD) since onset.
    - probs: decider probabilities over LABELS, or None if no answer yet.
    - decider_failed: the decider timed out or errored for this partial.
    """
    if speech_ms >= safety_net_ms:
        return Decision(Action.YIELD, f"safety_net {speech_ms:.0f}ms")
    if fast_path is FastPath.YIELD:
        return Decision(Action.YIELD, "fast_path_yield")
    if fast_path is FastPath.BACKCHANNEL:
        return Decision(Action.CONTINUE, "fast_path_backchannel")
    if probs is not None:
        p = yield_probability(probs)
        if p >= threshold:
            return Decision(Action.YIELD, f"decider p_yield={p:.2f}", p)
        top = max(probs, key=probs.get)
        return Decision(Action.CONTINUE, f"decider {top} p_yield={p:.2f}", p)
    if decider_failed:
        # Lean towards yielding on real words; ignore failures on a lone token (likely noise / filler).
        if word_count >= 2:
            return Decision(Action.YIELD, "decider_failed")
        return Decision(Action.CONTINUE, "decider_failed_single_token")
    return Decision(Action.WAIT, "pending")
