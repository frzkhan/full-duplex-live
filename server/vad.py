"""Server-side VAD over the mic stream: speech onset and continuous-speech duration.

STT partials can't measure how long the user has been talking, so the 2 s safety net and
the onset timestamp (for latency accounting) come from here.
"""

from __future__ import annotations

import time

import webrtcvad

FRAME_MS = 30


class SpeechTracker:
    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 2,
                 onset_frames: int = 3, hangover_ms: int = 300):
        self.sample_rate = sample_rate
        self.frame_bytes = sample_rate * FRAME_MS // 1000 * 2
        self._vad = webrtcvad.Vad(aggressiveness)
        self._buf = bytearray()
        self.onset_frames = onset_frames
        self.hangover_frames = max(1, hangover_ms // FRAME_MS)
        self._voiced_run = 0
        self._silence_run = 0
        self.speaking = False
        self.onset_at: float | None = None  # perf_counter() at speech onset
        self.voiced_frames = 0  # voiced frames since the last mark() (i.e. in the current STT segment)

    def feed(self, pcm: bytes) -> list[str]:
        """Feed PCM16 mono. Returns events: 'onset' / 'offset'."""
        events: list[str] = []
        self._buf.extend(pcm)
        while len(self._buf) >= self.frame_bytes:
            frame = bytes(self._buf[: self.frame_bytes])
            del self._buf[: self.frame_bytes]
            try:
                voiced = self._vad.is_speech(frame, self.sample_rate)
            except Exception:
                voiced = False
            if voiced:
                self.voiced_frames += 1
                self._voiced_run += 1
                self._silence_run = 0
                if not self.speaking and self._voiced_run >= self.onset_frames:
                    self.speaking = True
                    # Back-date onset to the first voiced frame.
                    self.onset_at = time.perf_counter() - (self._voiced_run * FRAME_MS) / 1000
                    events.append("onset")
            else:
                self._silence_run += 1
                self._voiced_run = 0
                if self.speaking and self._silence_run >= self.hangover_frames:
                    self.speaking = False
                    self.onset_at = None
                    events.append("offset")
        return events

    def heard_speech(self, min_frames: int = 3) -> bool:
        """Whether real speech (not silence) was heard since the last mark(). Scribe can
        hallucinate words like "No." from silence; those must not stop the agent."""
        return self.voiced_frames >= min_frames

    def mark(self) -> None:
        """Start a new segment (call on each STT commit)."""
        self.voiced_frames = 0

    def speech_ms(self) -> float:
        """Continuous speech so far (0 when silent). Short pauses under the hangover don't reset it."""
        if not self.speaking or self.onset_at is None:
            return 0.0
        return (time.perf_counter() - self.onset_at) * 1000
