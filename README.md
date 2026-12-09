# voice-live

A voice agent that **mimics full-duplex conversation** on top of ordinary half-duplex parts: streaming STT, an LLM, and streaming TTS. It isn't a true full-duplex speech model. It keeps talking while you speak and decides, utterance by utterance, whether to carry on or stop.

- **Backchannels** ("mm-hmm", "right", "I see"): it keeps talking, and they never enter the history.
- **Real interruptions** (questions, corrections, "wait…"): it stops at the next word boundary, truncates its own history to what you actually heard, says "Oh, sure—", and answers.
- **Safety net:** 2 s of continuous speech always makes it yield.

![Two-lane UI: your mic and the agent's voice on one scrolling timeline, with transcripts and decision markers](docs/screenshot.png)

*From the built-in preview: "Right, okay." is a backchannel and the agent keeps talking. Then "Wait, does checking…" interrupts, and the agent stops at a word boundary with its history cut to what was heard.*

## How it decides

1. **Speech check:** the server's VAD confirms real speech, so STT hallucinations are ignored.
2. **Word list:** instant keep-talking or stop for obvious cases.
3. **Decider:** DeepSeek Flash labels everything else as backchannel, needs a response, correction, or noise, from per-label probabilities.
4. **Policy:** it yields if P(needs a response) + P(correction) ≥ 0.35, on 2 s of continuous speech, or if the decider times out.

## Stack

| Part | Service |
|---|---|
| STT | ElevenLabs Scribe realtime |
| TTS | ElevenLabs Flash, multi-context WebSocket with alignment |
| LLM and decider | DeepSeek |
| Server | Python (FastAPI) |
| Frontend | Plain JS with AudioWorklets |

## Run

```bash
cp .env.example .env   # ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID, DEEPSEEK_API_KEY
uv sync
uv run uvicorn server.app:app --port 8000
```

Open http://localhost:8000 in Chrome and click **Start call**. Headphones help if the agent hears itself.

**Preview UI** (or `/?preview`) plays a simulated call with no mic and no API calls.

## Test

```bash
uv run pytest                              # offline tests
uv run python scripts/bench_decider.py     # decider accuracy and latency (DeepSeek only)
uv run python scripts/spike_apis.py        # live API checks (uses ElevenLabs credits)
```

## Limits

- **Decision latency:** about 2–3 s after you start speaking, mostly STT partial latency plus a DeepSeek round trip. That's well above human overlap timing.
- **Chrome only:** it relies on the browser's echo cancellation.
