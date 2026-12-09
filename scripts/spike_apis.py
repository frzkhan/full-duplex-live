"""Step 0 spike: verify the API behaviours the design depends on, before trusting them.

    uv run python scripts/spike_apis.py            # all
    uv run python scripts/spike_apis.py deepseek   # or: tts / stt

1. DeepSeek: model id exists; logprobs + top_logprobs come back with thinking disabled.
2. ElevenLabs TTS multi-stream: per-chunk alignment arrives; does audio keep coming after close_context?
3. Scribe realtime: partial latency and transcription of short backchannels, for each STT model.
   (Test audio is synthesized with your ElevenLabs voice, then streamed at real-time pace.)
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.config import settings  # noqa: E402
from server.tts import synthesize_pcm  # noqa: E402


async def spike_deepseek() -> None:
    print("\n=== DeepSeek ===")
    h = {"Authorization": f"Bearer {settings.deepseek_api_key}"}
    async with httpx.AsyncClient(base_url=settings.deepseek_base_url, headers=h, timeout=20) as c:
        r = await c.get("/models")
        print("models:", r.status_code, [m.get("id") for m in r.json().get("data", [])] if r.is_success else r.text[:200])
        body = {
            "model": settings.decider_model,
            "messages": [
                {"role": "system", "content": "Answer with one letter: A = backchannel, B = needs a response."},
                {"role": "user", "content": 'Assistant: "The plan costs"  User: "how much?"  ->'},
            ],
            "thinking": {"type": "disabled"},
            "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 20,
        }
        for i in range(3):
            t0 = time.perf_counter()
            r = await c.post("/chat/completions", json=body)
            ms = (time.perf_counter() - t0) * 1000
            if not r.is_success:
                print(f"  call {i}: HTTP {r.status_code} {r.text[:300]}")
                continue
            d = r.json()
            ch = d["choices"][0]
            lp = (ch.get("logprobs") or {}).get("content") or []
            tops = [(t["token"], round(t["logprob"], 3)) for t in (lp[0].get("top_logprobs") or [])][:6] if lp else None
            print(f"  call {i}: {ms:.0f} ms  content={ch['message'].get('content')!r}  top_logprobs={tops}  "
                  f"cache_hit={d.get('usage', {}).get('prompt_cache_hit_tokens')}")
        print("  -> logprobs supported" if tops else "  -> NO logprobs: decider will run in hard-label mode")


async def spike_tts() -> None:
    print("\n=== ElevenLabs TTS multi-stream-input ===")
    q = urlencode({"model_id": settings.tts_model, "output_format": f"pcm_{settings.tts_sample_rate}", "sync_alignment": "true"})
    url = f"wss://api.elevenlabs.io/v1/text-to-speech/{settings.elevenlabs_voice_id}/multi-stream-input?{q}"
    async with connect(url, additional_headers={"xi-api-key": settings.elevenlabs_api_key}, max_size=None) as ws:
        ctx = "spike1"
        t0 = time.perf_counter()
        await ws.send(json.dumps({"text": " ", "context_id": ctx}))
        await ws.send(json.dumps({"text": "This is a fairly long sentence so that generation takes a while. "
                                  "And here is a second sentence, which should still be generating when we cancel. ",
                                  "context_id": ctx, "flush": True}))
        chunks, after_close, closed_at = 0, 0, None
        try:
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=4)
                m = json.loads(raw)
                if m.get("audio"):
                    chunks += 1
                    al = m.get("alignment")
                    if chunks <= 3:
                        print(f"  chunk {chunks}: {len(base64.b64decode(m['audio']))} bytes  t={(time.perf_counter()-t0)*1000:.0f}ms  "
                              f"keys={sorted(m.keys())}  alignment chars={(al or {}).get('chars', [])[:12]}  "
                              f"starts={(al or {}).get('charStartTimesMs', [])[:4]}")
                    if closed_at is not None:
                        after_close += 1
                    if chunks == 2 and closed_at is None:
                        await ws.send(json.dumps({"context_id": ctx, "close_context": True}))
                        closed_at = time.perf_counter()
                        print("  sent close_context after chunk 2")
                if m.get("isFinal"):
                    print(f"  isFinal for {m.get('contextId')}")
                    break
        except asyncio.TimeoutError:
            pass
        print(f"  audio chunks after close_context: {after_close} "
              f"({'generation continues: client must drop by context id' if after_close else 'generation stops'})")

        # Normal end of turn (the live path): flush + close_context must yield isFinal.
        ctx2 = "spike2"
        await ws.send(json.dumps({"text": " ", "context_id": ctx2}))
        await ws.send(json.dumps({"text": "Short reply. ", "context_id": ctx2, "flush": True}))
        await ws.send(json.dumps({"text": "", "context_id": ctx2, "flush": True}))
        await ws.send(json.dumps({"context_id": ctx2, "close_context": True}))
        got_final, n = False, 0
        try:
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                if m.get("contextId") not in (None, ctx2):
                    continue
                n += bool(m.get("audio"))
                if m.get("isFinal"):
                    got_final = True
                    break
        except asyncio.TimeoutError:
            pass
        print(f"  normal end of turn: {n} audio chunks, isFinal={'yes' if got_final else 'NO (session watchdog will close turns)'}")


async def _stream_scribe(model: str, pcm16k: bytes, extra: dict) -> None:
    params = {"model_id": model, "audio_format": "pcm_16000", "commit_strategy": "vad",
              **extra}
    url = f"wss://api.elevenlabs.io/v1/speech-to-text/realtime?{urlencode(params)}"
    try:
        async with connect(url, additional_headers={"xi-api-key": settings.elevenlabs_api_key}, max_size=None) as ws:
            t0 = time.perf_counter()
            first_partial = None

            async def sender():
                step = 3200  # 100 ms
                silence = b"\x00" * step
                for i in range(0, len(pcm16k), step):
                    await ws.send(json.dumps({"message_type": "input_audio_chunk",
                                              "audio_base_64": base64.b64encode(pcm16k[i:i + step]).decode(),
                                              "commit": False, "sample_rate": 16000}))
                    await asyncio.sleep(0.1)
                for _ in range(15):  # trailing silence so VAD commits
                    await ws.send(json.dumps({"message_type": "input_audio_chunk",
                                              "audio_base_64": base64.b64encode(silence).decode(),
                                              "commit": False, "sample_rate": 16000}))
                    await asyncio.sleep(0.1)

            st = asyncio.create_task(sender())
            try:
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                    mt = m.get("message_type")
                    t = (time.perf_counter() - t0) * 1000
                    if mt == "partial_transcript" and m.get("text") and first_partial is None:
                        first_partial = t
                        print(f"    first partial @ {t:.0f} ms (audio starts at 0): {m['text']!r}")
                    elif mt == "committed_transcript":
                        print(f"    commit @ {t:.0f} ms: {m.get('text')!r}")
                    elif "error" in m:
                        print(f"    {mt}: {m.get('error')}")
                        break
            except asyncio.TimeoutError:
                pass
            st.cancel()
    except Exception as e:
        print(f"    connect failed: {e}")


def _resample_24k_to_16k(pcm24: bytes) -> bytes:
    import array
    src = array.array("h", pcm24)
    n = len(src) * 2 // 3
    out = array.array("h", [0] * n)
    for i in range(n):
        x = i * 1.5
        j = int(x)
        f = x - j
        a = src[j]
        b = src[j + 1] if j + 1 < len(src) else a
        out[i] = int(a + (b - a) * f)
    return out.tobytes()


async def spike_stt() -> None:
    print("\n=== Scribe realtime ===")
    phrases = ["Mm-hmm, right.", "Hold on a second.", "I see, okay.", "Okay, but what is the price?"]
    audio = {}
    for p in phrases:
        audio[p] = _resample_24k_to_16k(await synthesize_pcm(settings, p))
    configs = [
        ("scribe_v2_realtime", {"language_code": "en"}),
        ("scribe_v3_live", {"language_code": "en"}),
    ]
    for model, extra in configs:
        print(f"\n  {model} {extra}")
        for p in phrases:
            print(f"   {p!r}")
            await _stream_scribe(model, audio[p], extra)


async def main() -> None:
    missing = settings.missing()
    if missing:
        sys.exit(f"Missing env vars: {', '.join(missing)} (copy .env.example to .env)")
    which = set(sys.argv[1:]) or {"deepseek", "tts", "stt"}
    if "deepseek" in which:
        await spike_deepseek()
    if "tts" in which:
        await spike_tts()
    if "stt" in which:
        await spike_stt()


if __name__ == "__main__":
    asyncio.run(main())
