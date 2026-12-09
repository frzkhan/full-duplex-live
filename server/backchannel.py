"""Fast path: classify obvious backchannels (and obvious interruptions) without calling the decider.

A partial counts as a backchannel only when *every* token belongs to the backchannel vocabulary
and it is short, so "yeah, but..." falls through to the decider.
"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum


class FastPath(str, Enum):
    BACKCHANNEL = "backchannel"
    YIELD = "yield"
    NONE = "none"


# Single-token backchannels.
_BACKCHANNEL_WORDS = {
    "yeah", "yea", "yes", "yep", "yup", "ok", "okay", "right", "sure", "alright",
    "mmhmm", "mhm", "mm", "hmm", "hm", "uhhuh", "aha", "ah", "oh",
    "exactly", "true", "cool", "nice", "great", "totally", "absolutely", "indeed", "wow",
}

# Multi-token backchannel phrases (normalized, space-joined).
_BACKCHANNEL_PHRASES = {
    "i see", "got it", "makes sense", "of course", "go on", "i know", "oh okay", "oh ok",
    "uh huh", "mm hmm", "that makes sense", "fair enough", "sounds good", "i got it",
}
_MAX_PHRASE_LEN = max(len(p.split()) for p in _BACKCHANNEL_PHRASES)

# Obvious interruptions: yield immediately without asking the decider.
_YIELD_PHRASES = {
    "wait", "stop", "hold on", "hang on", "one second", "one sec", "sorry", "excuse me",
    "no", "nope", "what", "pardon", "actually", "but", "sorry what",
}

MAX_BACKCHANNEL_TOKENS = 4

_PUNCT = re.compile(r"[^\w\s]+", re.UNICODE)
_REPEAT = re.compile(r"(.)\1{2,}")  # "yeahhh" -> "yeahh"; "okayyy" -> "okayy" (tail fixed below)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("-", "")
    text = _PUNCT.sub(" ", text)
    text = _REPEAT.sub(r"\1\1", text)
    return " ".join(text.split())


def _strip_double_tail(tok: str) -> str:
    # "okayy" -> "okay", "yeahh" -> "yeah"
    if len(tok) > 2 and tok[-1] == tok[-2] and tok[:-1] in _BACKCHANNEL_WORDS:
        return tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    return [_strip_double_tail(t) for t in normalize(text).split()]


def _skip_backchannel_prefix(toks: list[str]) -> int:
    """Index of the first token not covered by leading backchannel words/phrases
    (greedy, longest phrase first)."""
    i = 0
    while i < len(toks):
        for n in range(min(_MAX_PHRASE_LEN, len(toks) - i), 1, -1):
            if " ".join(toks[i:i + n]) in _BACKCHANNEL_PHRASES:
                i += n
                break
        else:
            if toks[i] not in _BACKCHANNEL_WORDS:
                return i
            i += 1
    return i


def _is_backchannel(toks: list[str]) -> bool:
    """True if the tokens are entirely backchannel words/phrases and short."""
    return 0 < len(toks) <= MAX_BACKCHANNEL_TOKENS and _skip_backchannel_prefix(toks) == len(toks)


def _has_yield_cue(toks: list[str]) -> bool:
    """A yield phrase opening the utterance, optionally after backchannel words:
    "wait", "hold on", "okay, wait", "yeah but". Not "okay so what is..." (decider)."""
    i = _skip_backchannel_prefix(toks)
    for n in (2, 1):
        if len(toks[i:i + n]) == n and " ".join(toks[i:i + n]) in _YIELD_PHRASES:
            return True
    return False


def classify(text: str) -> FastPath:
    toks = tokens(text)
    if not toks:
        return FastPath.NONE
    if _is_backchannel(toks):
        return FastPath.BACKCHANNEL
    if _has_yield_cue(toks):
        return FastPath.YIELD
    return FastPath.NONE
