"""Word timeline built from ElevenLabs per-chunk alignment.

ElevenLabs alignment times are relative to each audio chunk, so we keep an absolute audio
offset derived from PCM byte counts. The raw `alignment` (not `normalizedAlignment`) is used
so character indices map back onto the exact text we sent, which is what history stores.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    start_ms: float
    end_ms: float
    char_start: int  # index into Timeline.text
    char_end: int    # exclusive


@dataclass
class Timeline:
    sample_rate: int = 24000
    text: str = ""            # concatenation of all aligned chars, in order
    audio_ms: float = 0.0     # absolute duration of audio received so far
    words: list[Word] = field(default_factory=list)
    _char_times: list[tuple[float, float]] = field(default_factory=list)
    _open_word: Word | None = None

    def add_chunk(self, pcm_bytes: int, alignment: dict | None) -> list[Word]:
        """Register an audio chunk. Returns the words that became complete with this chunk."""
        chunk_offset = self.audio_ms
        self.audio_ms += pcm_bytes / 2 / self.sample_rate * 1000.0
        if not alignment:
            return []
        chars = alignment.get("chars") or []
        starts = alignment.get("charStartTimesMs") or alignment.get("char_start_times_ms") or []
        durs = alignment.get("charDurationsMs") or alignment.get("char_durations_ms") or []
        completed: list[Word] = []
        for ch, st, du in zip(chars, starts, durs):
            abs_start = chunk_offset + st
            abs_end = abs_start + du
            idx = len(self.text)
            self.text += ch
            self._char_times.append((abs_start, abs_end))
            if ch.isspace():
                if self._open_word is not None:
                    completed.append(self._open_word)
                    self.words.append(self._open_word)
                    self._open_word = None
                continue
            if self._open_word is None:
                self._open_word = Word(ch, abs_start, abs_end, idx, idx + 1)
            else:
                w = self._open_word
                w.text += ch
                w.end_ms = abs_end
                w.char_end = idx + 1
        return completed

    def finish(self) -> list[Word]:
        """Close the trailing word at the end of a context."""
        if self._open_word is None:
            return []
        w = self._open_word
        self.words.append(w)
        self._open_word = None
        return [w]

    def all_words(self) -> list[Word]:
        return self.words + ([self._open_word] if self._open_word else [])

    def char_index_at(self, played_ms: float) -> int:
        """Number of characters fully spoken by `played_ms`, snapped to the end of the last
        complete word (we stop at word boundaries, so a partial word never counts)."""
        spoken = 0
        for w in self.all_words():
            if w.end_ms <= played_ms + 1.0:  # 1 ms tolerance for float rounding
                spoken = w.char_end
            else:
                break
        return spoken

    def spoken_text(self, played_ms: float) -> str:
        return self.text[: self.char_index_at(played_ms)]

    def sentence_at(self, played_ms: float) -> str:
        """The sentence the listener is currently hearing (for the decider's state)."""
        if not self.text:
            return ""
        pos = self.char_index_at(played_ms)
        # Find the sentence containing position `pos` (or the one just started).
        enders = ".!?\n"
        start = 0
        for i in range(min(pos, len(self.text)) - 1, -1, -1):
            if self.text[i] in enders:
                start = i + 1
                break
        end = len(self.text)
        for i in range(max(pos, start), len(self.text)):
            if self.text[i] in enders:
                end = i + 1
                break
        return self.text[start:end].strip()
