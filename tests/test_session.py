"""State-machine tests with fake STT/TTS/LLM/decider and a fake browser socket."""

import asyncio
import json

import pytest

from server.config import Settings
from server.decider.base import DeciderResult
from server.session import Session, State

SR = 24000


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, s):
        self.sent.append(json.loads(s))

    def of(self, t):
        return [m for m in self.sent if m["type"] == t]


class FakeDecider:
    name = "fake"

    def __init__(self, probs):
        self.probs = probs
        self.calls = []

    async def classify(self, agent_sentence, user_text):
        self.calls.append((agent_sentence, user_text))
        await asyncio.sleep(0.01)
        return DeciderResult(dict(self.probs), 10.0)


class FakeLLM:
    def __init__(self, text):
        self.text = text

    async def stream(self, messages):
        for w in self.text.split(" "):
            yield w + " "


class FakeTTS:
    def __init__(self):
        self.sent = []
        self.cancelled = []
        self.ended = []

    async def ensure_connected(self): ...
    async def open_context(self, ctx): ...
    async def send_text(self, ctx, text, flush=True): self.sent.append((ctx, text))
    async def end_context(self, ctx): self.ended.append(ctx)
    async def cancel_context(self, ctx): self.cancelled.append(ctx)
    async def close(self): ...


def align(text, per_char=50.0):
    return {"chars": list(text), "charStartTimesMs": [i * per_char for i in range(len(text))],
            "charDurationsMs": [per_char] * len(text)}


def make(probs, reply="The basic plan is cheap. The pro plan adds unlimited calls."):
    s = Settings()
    object.__setattr__(s, "decider_debounce_ms", 0)
    ws = FakeWS()
    sess = Session(ws, s, FakeDecider(probs))
    sess.llm = FakeLLM(reply)
    sess.tts = FakeTTS()
    sess._log = lambda rec: None
    sess.vad.voiced_frames = 10**6  # pretend the VAD heard real speech (tests drive STT directly)
    sess.vad.mark = lambda: None
    return sess, ws


async def speak_turn(sess, user="tell me about plans"):
    """Start a response and deliver its audio as one aligned chunk (agent now SPEAKING)."""
    await sess._start_response(user, after_interrupt=False)
    turn = sess.turn
    while turn.context_id not in sess.tts.ended:  # LLM finished; watchdog now waits for audio
        await asyncio.sleep(0.005)
    text = turn.llm_text
    await sess.on_tts_audio(turn.context_id, b"\x00\x00" * int(SR * len(text) * 0.05), align(text))
    return turn


BACKCHANNEL = {"backchannel": 0.9, "needs_response": 0.05, "correction": 0.0, "noise": 0.05}
NEEDS = {"backchannel": 0.1, "needs_response": 0.85, "correction": 0.05, "noise": 0.0}


async def test_backchannel_is_ignored_and_not_in_history():
    sess, ws = make(NEEDS)
    turn = await speak_turn(sess)
    assert sess.state is State.SPEAKING
    await sess.on_partial("okay")
    await asyncio.sleep(0.05)
    await sess.on_commit("okay, right", "en")
    assert not ws.of("stop_at_boundary")
    assert sess.turn is turn and not turn.cancelled
    assert [m["role"] for m in sess.history.messages] == ["user"]
    assert ws.of("overlap_end")
    assert not sess.decider.calls  # fast path handled it


async def test_decider_backchannel_keeps_talking():
    sess, ws = make(BACKCHANNEL)
    turn = await speak_turn(sess)
    await sess.on_partial("oh nice that sounds good")
    await asyncio.sleep(0.05)
    await sess.on_commit("oh nice that sounds good", "en")
    assert not ws.of("stop_at_boundary")
    assert not turn.cancelled
    assert len(sess.decider.calls) == 1  # partial result cached and reused on commit


async def test_needs_response_yields_and_truncates_history():
    sess, ws = make(NEEDS)
    turn = await speak_turn(sess)
    turn.played_ms = 300
    await sess.on_partial("how much does the pro")

    async def browser():
        while not ws.of("stop_at_boundary"):
            await asyncio.sleep(0.005)
        # "The basic plan is cheap." -> "cheap." ends at 24 chars * 50 ms = 1200 ms
        await sess.on_client_message({"type": "stopped", "ctx": turn.context_id, "ms": 1200})

    await asyncio.gather(browser(), asyncio.sleep(0.1))
    assert turn.cancelled
    assert sess.tts.cancelled == [turn.context_id]
    assistant = [m for m in sess.history.messages if m["role"] == "assistant"]
    assert assistant[-1]["content"] == "The basic plan is cheap.—"
    assert sess.history.pending_remainder is None or "pro plan" in sess.history.pending_remainder
    y = ws.of("yielded")[0]
    assert y["spoken"].strip() == "The basic plan is cheap."
    assert "unlimited calls" in y["remainder"]

    # The full committed utterance (not the partial) becomes the next user turn.
    await sess.on_commit("how much does the pro plan cost?", "en")
    assert sess.history.messages[-1] == {"role": "user", "content": "how much does the pro plan cost?"}
    assert sess.turn is not None and sess.turn is not turn


async def test_fast_yield_cue_stops_without_decider():
    sess, ws = make(BACKCHANNEL)
    turn = await speak_turn(sess)

    async def browser():
        while not ws.of("stop_at_boundary"):
            await asyncio.sleep(0.005)
        await sess.on_client_message({"type": "stopped", "ctx": turn.context_id, "ms": 0})

    await sess.on_partial("hold on a second")
    await asyncio.gather(browser(), asyncio.sleep(0.05))
    assert turn.cancelled and not sess.decider.calls
    # Nothing spoken yet -> no assistant message, whole answer kept aside for resuming.
    assert [m["role"] for m in sess.history.messages] == ["user"]


async def test_safety_net_yields_on_long_speech():
    sess, ws = make(BACKCHANNEL)
    turn = await speak_turn(sess)
    await sess.on_partial("so basically what I was thinking is that")
    await asyncio.sleep(0.05)
    assert not turn.cancelled  # decider said backchannel
    sess.vad.speaking = True
    import time
    sess.vad.onset_at = time.perf_counter() - 2.1
    sess.stt.send_audio = lambda pcm: asyncio.sleep(0)
    sess.vad.feed = lambda pcm: []

    async def browser():
        while not ws.of("stop_at_boundary"):
            await asyncio.sleep(0.005)
        await sess.on_client_message({"type": "stopped", "ctx": turn.context_id, "ms": 500})

    await asyncio.gather(sess.on_mic(b"\x00" * 960), browser())
    await asyncio.sleep(0.02)
    assert turn.cancelled
    assert "safety_net" in ws.of("stop_at_boundary")[0]["reason"]


async def test_completed_turn_goes_to_history_on_playback_end():
    sess, ws = make(NEEDS)
    turn = await speak_turn(sess)
    await sess.on_client_message({"type": "played", "ctx": turn.context_id, "ms": 9999})
    assert sess.state is State.LISTENING
    assert sess.history.messages[-1]["role"] == "assistant"
    assert "unlimited calls" in sess.history.messages[-1]["content"]


@pytest.mark.parametrize("text", ["okay", "yeah"])
async def test_listening_backchannel_is_a_normal_turn(text):
    sess, ws = make(NEEDS)
    await sess.on_commit(text, None)
    assert sess.history.messages[-1] == {"role": "user", "content": text}
    sess.turn.task.cancel()


async def test_missing_isfinal_watchdog_closes_turn():
    sess, ws = make(NEEDS)
    turn = await speak_turn(sess)
    turn.last_audio_at -= 20  # audio went quiet long ago and isFinal never came
    await asyncio.wait_for(turn.task, timeout=2)
    assert turn.final and ws.of("audio_end")


async def test_stt_text_without_vad_speech_is_ignored():
    """Scribe hallucinated "No." from silence in a live run; it must not stop the agent."""
    from server.vad import SpeechTracker
    sess, ws = make(NEEDS)
    sess.vad = SpeechTracker()  # real tracker: no audio fed, so no speech heard
    turn = await speak_turn(sess)
    await sess.on_partial("No.")
    await sess.on_commit("No.", "en")
    await asyncio.sleep(0.02)
    assert not ws.of("stop_at_boundary") and not turn.cancelled
    assert [m["role"] for m in sess.history.messages] == ["user"]


async def test_watchdog_does_not_close_turn_during_slow_tts():
    sess, ws = make(NEEDS)
    turn = await speak_turn(sess)
    turn.last_audio_at -= 3  # 3 s gap between sentences is normal for ElevenLabs here
    await asyncio.sleep(0.4)
    assert not turn.final and sess.turn is turn
    turn.task.cancel()
