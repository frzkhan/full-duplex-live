"""FastAPI entry point: serves the demo page and one WebSocket per call.

Run:  uv run uvicorn server.app:app --port 8000
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, settings
from .decider.base import make_decider
from .session import Session

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")

decider = make_decider(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = settings.missing()
    if missing:
        log.warning("missing env vars: %s (copy .env.example to .env)", ", ".join(missing))
    # No external API calls at startup: acknowledgment clips and the decider are warmed when a
    # call actually starts (see Session.start), so restarts and UI previews cost no credits.
    yield
    await decider.aclose()


app = FastAPI(lifespan=lifespan)
WEB = ROOT / "web"


@app.middleware("http")
async def no_cache(request, call_next):
    """Always serve the latest page and scripts. A cached old app.js paired with a new
    index.html breaks the UI (e.g. "Cannot set properties of null")."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/config")
async def config():
    return {
        "decider": decider.name,
        "decider_model": settings.decider_model if decider.name == "deepseek" else settings.ollama_decider_model,
        "stt_model": settings.stt_model,
        "tts_model": settings.tts_model,
        "yield_threshold": settings.yield_threshold,
        "safety_net_ms": settings.safety_net_ms,
        "missing": settings.missing(),
    }


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    missing = settings.missing()
    if missing:
        await ws.send_text(json.dumps({"type": "error", "message": f"Missing env vars: {', '.join(missing)}"}))
        await ws.close()
        return
    session = Session(ws, settings, decider)
    try:
        await session.start()
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.on_mic(msg["bytes"])
            elif msg.get("text") is not None:
                await session.on_client_message(json.loads(msg["text"]))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.exception("session error")
        try:
            await ws.send_text(json.dumps({"type": "error", "message": repr(e)}))
        except Exception:
            pass
    finally:
        await session.close()
