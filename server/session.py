"""One browser call: the interruption-handling state machine.

LISTENING  -> user's committed utterance starts a response
RESPONDING -> LLM is generating / acknowledgment playing, no agent speech audio yet
SPEAKING   -> agent audio is playing in the browser

Any user speech while the agent is active (RESPONDING or SPEAKING) opens an Overlap. The agent
keeps talking at full volume while the overlap is classified (fast path, then decider). It
yields only on needs_response / correction, decider failure, or the 2 s safety net. A
backchannel's committed transcript is dropped, never added to history.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from fastapi import WebSocket

from . import backchannel
from .backchannel import FastPath
from .config import Settings
from .decider.base import Decider
from .fillers import fillers
from .history import History
from .llm import DeepSeekLLM, SentenceChunker
from .policy import Action, Decision, decide
from .stt import ScribeClient
from .timeline import Timeline
from .tts import ElevenLabsTTS
from .vad import SpeechTracker

log = logging.getLogger("session")


class State(str, Enum):
    LISTENING = "listening"
    RESPONDING = "responding"
    SPEAKING = "speaking"


@dataclass
class AgentTurn:
    context_id: str
    sample_rate: int
    ack_text: str = ""
    ack_ctx: str | None = None
    llm_text: str = ""
    task: asyncio.Task | None = None
    cancelled: bool = False
    audio_started: bool = False
    final: bool = False
    last_audio_at: float = 0.0
    played_ms: float = 0.0
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    stopped_ctx: str | None = None
    stopped_ms: float = 0.0
    started_at: float = field(default_factory=time.perf_counter)
    timeline: Timeline = None  # type: ignore[assignment]

    def __post_init__(self):
        self.timeline = Timeline(sample_rate=self.sample_rate)


@dataclass
class Overlap:
    onset_at: float
    partial: str = ""
    yielded: bool = False
    safety_fired: bool = False
    yield_done: asyncio.Event = field(default_factory=asyncio.Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    loop_task: asyncio.Task | None = None
    cache: dict[str, Decision] = field(default_factory=dict)  # text -> decision
    agent_sentence: str = ""


def _word_json(text: str, start_ms: float, end_ms: float) -> dict:
    """A spoken word for the browser: text plus its timing within the context's audio."""
    return {"w": text, "s": round(start_ms, 1), "e": round(end_ms, 1)}


def _map_aligned_prefix(full_text: str, aligned_prefix: str) -> int:
    """Index into full_text covering the same non-whitespace characters as aligned_prefix.
    (The aligned text is what ElevenLabs saw; it can differ from the LLM text in whitespace.)"""
    need = sum(1 for c in aligned_prefix if not c.isspace())
    if need == 0:
        return 0
    seen = 0
    for i, c in enumerate(full_text):
        if not c.isspace():
            seen += 1
            if seen == need:
                return i + 1
    return len(full_text)


class Session:
    def __init__(self, ws: WebSocket, settings: Settings, decider: Decider):
        self.ws = ws
        self.s = settings
        self.decider = decider
        self.state = State.LISTENING
        self.history = History()
        self.turn: AgentTurn | None = None
        self.overlap: Overlap | None = None
        self.vad = SpeechTracker(sample_rate=settings.mic_sample_rate)
        self.llm = DeepSeekLLM(settings)
        self.stt = ScribeClient(settings, self.on_partial, self.on_commit, self.on_error)
        self.tts = ElevenLabsTTS(settings, self.on_tts_audio, self.on_tts_final)
        self._send_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._log_path = settings.log_dir / "decisions.jsonl"
        settings.log_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ plumbing
    async def start(self) -> None:
        await self.stt.connect()
        await self.tts.ensure_connected()
        self._spawn(self.decider.warmup())  # fresh keep-alive connection + prefix cache
        self._spawn(fillers.ensure_loaded(self.s))  # ack clips: rendered once, then from disk cache
        await self._set_state(State.LISTENING)

    async def close(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self.turn and self.turn.task:
            self.turn.task.cancel()
        await self.stt.close()
        await self.tts.close()

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._task_done)
        return t

    def _task_done(self, t: asyncio.Task) -> None:
        self._tasks.discard(t)
        if not t.cancelled() and t.exception():
            log.exception("task failed", exc_info=t.exception())

    async def send(self, msg: dict) -> None:
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(msg, ensure_ascii=False))
            except Exception:
                pass

    async def _set_state(self, state: State) -> None:
        self.state = state
        await self.send({"type": "state", "state": state.value})

    async def _send_history(self) -> None:
        await self.send({"type": "history", "messages": self.history.messages})

    def _log(self, rec: dict) -> None:
        rec["ts"] = time.time()
        with self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _agent_active(self) -> bool:
        return self.turn is not None and not self.turn.cancelled

    async def on_error(self, message: str) -> None:
        log.warning(message)
        await self.send({"type": "error", "message": message})

    # ------------------------------------------------------------------ browser input
    async def on_mic(self, pcm: bytes) -> None:
        for ev in self.vad.feed(pcm):
            if ev == "onset" and self._agent_active() and self.overlap is None:
                self._new_overlap(self.vad.onset_at or time.perf_counter())
            await self.send({"type": "vad", "speaking": ev == "onset"})
            if ev == "offset" and self.overlap and not self.overlap.partial.strip():
                self._spawn(self._expire_silent_overlap(self.overlap))
        ov = self.overlap
        # Safety net: 2+ s of continuous speech that the STT recognises as words.
        if (ov and not ov.yielded and not ov.safety_fired and ov.partial.strip() and self._agent_active()
                and self.vad.speech_ms() >= self.s.safety_net_ms):
            ov.safety_fired = True
            d = Decision(Action.YIELD, f"safety_net {self.vad.speech_ms():.0f}ms")
            self._record(ov, ov.partial, d, FastPath.NONE, None, final=False)
            self._spawn(self._do_yield(ov, d))
        await self.stt.send_audio(pcm)

    async def on_client_message(self, msg: dict) -> None:
        t = msg.get("type")
        turn = self.turn
        if t == "playhead":
            if turn and msg.get("ctx") == turn.context_id:
                turn.played_ms = float(msg.get("ms", 0))
        elif t == "stopped":
            if turn:
                turn.stopped_ctx = msg.get("ctx")
                turn.stopped_ms = float(msg.get("ms", 0))
                turn.stopped.set()
        elif t == "played":
            if turn and not turn.cancelled and msg.get("ctx") == turn.context_id:
                await self._finish_turn(turn)
        elif t == "reset":
            self.history = History()
            await self._send_history()

    # ------------------------------------------------------------------ overlap handling
    def _new_overlap(self, onset_at: float) -> Overlap:
        ov = Overlap(onset_at=onset_at)
        if self.turn:
            ov.agent_sentence = self._current_agent_sentence(self.turn)
        ov.loop_task = self._spawn(self._overlap_loop(ov))
        self.overlap = ov
        return ov

    async def _expire_silent_overlap(self, ov: Overlap) -> None:
        await asyncio.sleep(1.5)
        if self.overlap is ov and not ov.partial.strip() and not ov.yielded:
            if ov.loop_task:
                ov.loop_task.cancel()
            self.overlap = None
            await self.send({"type": "overlap_end", "result": "noise (no words)"})

    def _current_agent_sentence(self, turn: AgentTurn) -> str:
        sent = turn.timeline.sentence_at(turn.played_ms)
        if sent:
            return sent
        return turn.ack_text or turn.llm_text[:200]

    async def on_partial(self, text: str) -> None:
        await self.send({"type": "partial", "text": text})
        if not text.strip() or not self.vad.heard_speech():
            return  # no real speech behind this text (STT hallucination on silence / residual echo)
        ov = self.overlap
        if ov is None:
            if not self._agent_active():
                return
            ov = self._new_overlap(time.perf_counter())
        ov.partial = text
        if self.turn:
            ov.agent_sentence = self._current_agent_sentence(self.turn)
        ov.changed.set()

    async def _overlap_loop(self, ov: Overlap) -> None:
        """Single-flight re-classification of the growing partial. A backchannel verdict on an
        early partial isn't final: we keep going until commit or yield."""
        last = None
        while not ov.yielded:
            await ov.changed.wait()
            ov.changed.clear()
            text = ov.partial
            if ov.yielded or not text.strip() or text == last:
                continue
            d = await self._evaluate(ov, text, final=False)
            last = text
            if d.action is Action.YIELD and self._agent_active():
                await self._do_yield(ov, d)
                return

    async def _evaluate(self, ov: Overlap, text: str, *, final: bool) -> Decision:
        if text in ov.cache:
            return ov.cache[text]
        fp = backchannel.classify(text)
        words = len(backchannel.tokens(text))
        kw = dict(threshold=self.s.yield_threshold, safety_net_ms=self.s.safety_net_ms, word_count=words)
        d = decide(fast_path=fp, probs=None, speech_ms=self.vad.speech_ms(), decider_failed=False, **kw)
        if d.action is not Action.WAIT:
            self._record(ov, text, d, fp, None, final=final)
            ov.cache[text] = d
            return d
        if not final and self.s.decider_debounce_ms > 0:
            await asyncio.sleep(self.s.decider_debounce_ms / 1000)
            if ov.partial != text and ov.partial.strip():  # newer words arrived: classify those
                text = ov.partial
                fp = backchannel.classify(text)
                kw["word_count"] = len(backchannel.tokens(text))
                if fp is not FastPath.NONE:
                    d = decide(fast_path=fp, probs=None, speech_ms=self.vad.speech_ms(), decider_failed=False, **kw)
                    self._record(ov, text, d, fp, None, final=final)
                    return d
        res = None
        try:
            res = await asyncio.wait_for(
                self.decider.classify(ov.agent_sentence, text), timeout=self.s.decider_timeout_ms / 1000
            )
            d = decide(fast_path=fp, probs=res.probs, speech_ms=self.vad.speech_ms(), decider_failed=False, **kw)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            reason = "timeout" if isinstance(e, (asyncio.TimeoutError, TimeoutError)) else repr(e)[:120]
            d = decide(fast_path=fp, probs=None, speech_ms=self.vad.speech_ms(), decider_failed=True, **kw)
            d = Decision(d.action, f"{d.reason} ({reason})", d.yield_prob)
        self._record(ov, text, d, fp, res, final=final)
        ov.cache[text] = d
        return d

    def _record(self, ov: Overlap, text: str, d: Decision, fp: FastPath, res, *, final: bool) -> None:
        since_onset = (time.perf_counter() - ov.onset_at) * 1000
        rec = {
            "user": text,
            "agent_sentence": ov.agent_sentence,
            "fast_path": fp.value,
            "action": d.action.value,
            "reason": d.reason,
            "p_yield": d.yield_prob,
            "probs": res.probs if res else None,
            "decider_ms": round(res.latency_ms) if res else None,
            "hard_label_only": res.hard_label_only if res else None,
            "cache_hit_tokens": res.meta.get("cache_hit_tokens") if res else None,
            "since_onset_ms": round(since_onset),
            "speech_ms": round(self.vad.speech_ms()),
            "final": final,
            "decider": self.decider.name,
        }
        self._log(rec)
        self._spawn(self.send({"type": "decision", **rec}))

    async def _do_yield(self, ov: Overlap, d: Decision) -> None:
        if ov.yielded:
            return
        ov.yielded = True  # set synchronously: exactly one yield per overlap
        try:
            turn = self.turn
            if turn is None or turn.cancelled:
                return
            turn.cancelled = True
            if turn.task:
                turn.task.cancel()
            self._spawn(self.tts.cancel_context(turn.context_id))
            await self.send({"type": "stop_at_boundary", "reason": d.reason})
            try:
                await asyncio.wait_for(turn.stopped.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                turn.stopped_ctx, turn.stopped_ms = turn.context_id, turn.played_ms

            remainder = turn.llm_text
            idx = 0
            in_answer = turn.stopped_ctx == turn.context_id  # past the ack, into the answer audio
            if in_answer:
                idx = _map_aligned_prefix(turn.llm_text, turn.timeline.spoken_text(turn.stopped_ms))
            spoken = turn.llm_text[:idx]
            if idx > 0 or (in_answer and turn.ack_text):
                prefix = (turn.ack_text + " ") if turn.ack_text else ""
                self.history.record_interrupted_assistant(prefix + turn.llm_text, len(prefix) + idx)
            elif turn.llm_text:
                # Nothing of the answer was heard (stopped during the ack or before the first
                # word): no assistant message; keep the answer aside so the model can resume.
                self.history.pending_remainder = turn.llm_text
            await self.send({
                "type": "yielded", "reason": d.reason, "spoken": spoken,
                "remainder": remainder[len(spoken):], "since_onset_ms": round((time.perf_counter() - ov.onset_at) * 1000),
            })
            self.turn = None
            await self._set_state(State.LISTENING)
            await self._send_history()
        finally:
            ov.yield_done.set()

    # ------------------------------------------------------------------ user turns
    async def on_commit(self, text: str, language: str | None) -> None:
        text = (text or "").strip()
        heard = self.vad.heard_speech()
        self.vad.mark()
        if text and not heard:
            await self.send({"type": "overlap_end", "result": f"ignored STT text with no speech detected: {text!r}"})
            text = ""
        await self.send({"type": "commit", "text": text, "language": language})
        ov = self.overlap
        if ov is None and self._agent_active() and text:
            ov = self._new_overlap(self.vad.onset_at or time.perf_counter())
            ov.partial = text
        if ov is None:
            if text:
                await self._start_response(text, after_interrupt=False)
            return

        # This commit closes the overlap.
        self.overlap = None
        if ov.loop_task and not ov.yielded:
            ov.loop_task.cancel()
        if ov.yielded:
            await ov.yield_done.wait()
            if text:
                await self._start_response(text, after_interrupt=True)
            return
        if not text:
            await self.send({"type": "overlap_end", "result": "noise (empty commit)"})
            return
        if not self._agent_active():
            # The agent finished while the user was still talking: the floor is theirs now, so
            # treat it as an ordinary turn (dropping it would leave dead air).
            await self._start_response(text, after_interrupt=False)
            return
        ov.partial = text
        d = await self._evaluate(ov, text, final=True)
        if d.action is Action.YIELD and self._agent_active():
            await self._do_yield(ov, d)
            await self._start_response(text, after_interrupt=True)
        elif d.action is Action.YIELD:
            await self._start_response(text, after_interrupt=False)
        else:
            # Backchannel / noise: the agent keeps going and history is untouched.
            await self.send({"type": "overlap_end", "result": f"dropped: {d.reason}", "text": text})

    async def _start_response(self, text: str, *, after_interrupt: bool) -> None:
        if self.turn is not None:  # defensive: never run two agent turns at once
            self.turn.cancelled = True
            if self.turn.task:
                self.turn.task.cancel()
            await self.send({"type": "stop_at_boundary", "reason": "superseded"})
        self.history.add_user(text)
        await self._send_history()
        turn = AgentTurn(context_id=uuid.uuid4().hex[:12], sample_rate=self.s.tts_sample_rate)
        if after_interrupt:
            clip = fillers.pick()
            if clip:
                turn.ack_text, pcm = clip
                turn.ack_ctx = f"ack-{turn.context_id}"
                ack_ms = len(pcm) / 2 / self.s.tts_sample_rate * 1000
                await self.send({"type": "audio", "ctx": turn.ack_ctx, "pcm": base64.b64encode(pcm).decode(),
                                 "words": [_word_json(turn.ack_text, 0.0, ack_ms)], "ack": True})
                await self.send({"type": "audio_end", "ctx": turn.ack_ctx, "words": []})
        self.turn = turn
        await self._set_state(State.RESPONDING)
        turn.task = self._spawn(self._run_turn(turn))

    async def _run_turn(self, turn: AgentTurn) -> None:
        messages = self.history.build()
        self.history.consume_interruption()
        try:
            await self.tts.open_context(turn.context_id)
            chunker = SentenceChunker()
            async for delta in self.llm.stream(messages):
                if turn.cancelled:
                    return
                turn.llm_text += delta
                for piece in chunker.push(delta):
                    await self.tts.send_text(turn.context_id, piece)
            for piece in chunker.flush():
                await self.tts.send_text(turn.context_id, piece)
            if not turn.llm_text.strip():
                await self._finish_turn(turn)
                return
            await self.tts.end_context(turn.context_id)
            await self._await_final(turn)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await self.on_error(f"response failed: {e!r}")
            if self.turn is turn:
                turn.cancelled = True
                self.turn = None
                await self._set_state(State.LISTENING)

    async def _await_final(self, turn: AgentTurn, quiet_s: float = 8.0) -> None:
        """Watchdog: if ElevenLabs never sends isFinal, close the turn once audio has been quiet
        for a while; otherwise the agent would stay 'active' and swallow every later utterance.
        Generous on purpose: ElevenLabs can take 1-2+ s per flushed sentence, and a short window
        closed turns mid-answer."""
        start = time.perf_counter()
        while not turn.final and not turn.cancelled and self.turn is turn:
            await asyncio.sleep(0.25)
            last = turn.last_audio_at or start
            if time.perf_counter() - last > quiet_s:
                log.warning("no isFinal for %s after %.1fs of silence; closing turn", turn.context_id, quiet_s)
                await self.on_tts_final(turn.context_id)
                return

    async def on_tts_audio(self, ctx: str, pcm: bytes, alignment: dict | None) -> None:
        turn = self.turn
        if turn is None or turn.cancelled or ctx != turn.context_id:
            return  # late audio from a cancelled context
        turn.last_audio_at = time.perf_counter()
        words = turn.timeline.add_chunk(len(pcm), alignment)
        if not turn.audio_started:
            turn.audio_started = True
            await self.send({"type": "ttfa", "ms": round((time.perf_counter() - turn.started_at) * 1000)})
            await self._set_state(State.SPEAKING)
        await self.send({
            "type": "audio", "ctx": ctx, "pcm": base64.b64encode(pcm).decode(),
            "words": [_word_json(w.text, w.start_ms, w.end_ms) for w in words],
        })

    async def on_tts_final(self, ctx: str) -> None:
        turn = self.turn
        if turn is None or turn.cancelled or ctx != turn.context_id or turn.final:
            return
        turn.final = True
        words = turn.timeline.finish()
        await self.send({"type": "audio_end", "ctx": ctx, "words": [_word_json(w.text, w.start_ms, w.end_ms) for w in words]})
        if not turn.audio_started:
            if turn.llm_text.strip():
                # ElevenLabs ends the context with no audio (instead of an error) when the voice
                # isn't usable on this plan, e.g. Voice Library voices on the free tier.
                await self.on_error(
                    "TTS returned no audio for this reply. Check ELEVENLABS_VOICE_ID is usable on your "
                    "plan (Voice Library voices need a paid plan) and TTS_MODEL works on the streaming endpoint."
                )
            await self._finish_turn(turn)

    async def _finish_turn(self, turn: AgentTurn) -> None:
        if self.turn is not turn:
            return
        text = turn.llm_text.strip()
        if text:
            self.history.add_assistant(f"{turn.ack_text} {text}".strip() if turn.ack_text else text)
        self.turn = None
        await self._set_state(State.LISTENING)
        await self._send_history()
