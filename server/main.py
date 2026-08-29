"""FastAPI server — WebSocket endpoint and static file serving."""

import asyncio
import base64
import datetime
import json
import logging
import pathlib
import re
import secrets

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               PlainTextResponse)
from fastapi.staticfiles import StaticFiles
from starlette.requests import HTTPConnection

from server import memory, prompts, review, topic
from server.config import Config
from server.llm import LLMClient
from server.session import SessionManager
from server.stt import SpeechToText
from server.tts import TextToSpeech
from server.vad import VoiceActivityDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

config = Config()
app = FastAPI(title="VoiceAgentWeb")

_COOKIE = "va_token"


class NoCache:
    """Tell the browser never to reuse a cached page or asset.

    An installed iOS home-screen app caches CSS and JS aggressively and will keep
    showing an old build long after the server changed — which looks exactly like
    "the fix didn't work". We iterate on this constantly and it is one small app on
    a LAN, so correctness beats caching every time.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def add_headers(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                # Drop any caching headers StaticFiles set, then forbid caching.
                headers[:] = [
                    (k, v) for (k, v) in headers
                    if k.lower() not in (b"cache-control", b"etag", b"last-modified")
                ]
                headers.append((b"cache-control", b"no-store, must-revalidate"))
            await send(message)

        await self.app(scope, receive, add_headers)


class TokenGate:
    """Gate pages, assets AND the WebSocket on one shared secret.

    Deliberately raw ASGI, not @app.middleware("http"): that decorator only ever
    sees scope["type"] == "http", so the /ws upgrade sails straight past it. The
    WebSocket is the route that matters here — it is the one that can write to
    memory.json, which feeds Jugnu's system prompt. Verified by test.

    Arrive once with ?k=<token> and it is stored in a cookie, so the home-screen
    icon keeps working, the WebSocket upgrade carries it automatically, and the
    secret stops appearing in the URL bar. Empty token disables the gate.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = config.access_token
        if not token or scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)

        conn = HTTPConnection(scope)
        supplied = conn.query_params.get("k") or conn.cookies.get(_COOKIE, "")
        if not secrets.compare_digest(supplied, token):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await PlainTextResponse("Not found", status_code=404)(scope, receive, send)
            return

        if scope["type"] != "http" or not conn.query_params.get("k"):
            return await self.app(scope, receive, send)

        # Token came in on the URL — mint the cookie so it only has to happen once.
        async def send_with_cookie(message):
            if message["type"] == "http.response.start":
                cookie = (
                    f"{_COOKIE}={token}; Max-Age={60 * 60 * 24 * 365}; "
                    "Path=/; HttpOnly; SameSite=Lax"
                )
                message.setdefault("headers", []).append(
                    (b"set-cookie", cookie.encode())
                )
            await send(message)

        await self.app(scope, receive, send_with_cookie)

# Shared model instances
vad: VoiceActivityDetector | None = None
stt: SpeechToText | None = None

# TTS: cache loaded engines, track which is active
_tts_cache: dict[str, TextToSpeech] = {}
_active_tts: TextToSpeech | None = None
_active_tts_engine: str = config.tts_engine
_tts_load_lock = asyncio.Lock()


def _build_tts(engine: str) -> TextToSpeech:
    """Create a TextToSpeech instance for the given engine."""
    return TextToSpeech(
        engine=engine,
        piper_model_path=config.piper_model_path,
        xtts_model_name=config.xtts_model_name,
        xtts_voice_sample=config.xtts_voice_sample,
        xtts_language=config.xtts_language,
        qwen3_model_name=config.qwen3_model_name,
        qwen3_voice_instruct=config.qwen3_voice_instruct,
        qwen3_language=config.qwen3_language,
        speed=config.tts_speed,
    )


async def _load_tts_engine(engine: str) -> TextToSpeech:
    """Load a TTS engine (cached). Returns the instance."""
    global _active_tts, _active_tts_engine

    async with _tts_load_lock:
        if engine not in _tts_cache:
            logger.info(f"Loading TTS engine: {engine}")
            _tts_cache[engine] = await asyncio.to_thread(_build_tts, engine)
            logger.info(f"TTS engine loaded: {engine}")

        _active_tts = _tts_cache[engine]
        _active_tts_engine = engine
        return _active_tts


@app.on_event("startup")
async def startup():
    global vad, stt
    logger.info("Loading models...")

    logger.info("  Loading VAD (Silero)...")
    vad = await asyncio.to_thread(
        VoiceActivityDetector,
        threshold=config.vad_threshold,
        silence_duration_ms=config.silence_duration_ms,
        sample_rate=config.sample_rate,
        chunk_size=config.chunk_size,
    )

    logger.info("  Loading STT (whisper.cpp)...")
    stt = await asyncio.to_thread(SpeechToText, model_name=config.whisper_model)

    logger.info(f"  Loading TTS (engine={config.tts_engine})...")
    await _load_tts_engine(config.tts_engine)

    logger.info("  Checking Ollama...")
    llm = LLMClient(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        system_prompt=config.system_prompt,
        max_turns=config.max_conversation_turns,
        max_sentences=config.max_sentences,
        max_reply_tokens=config.max_reply_tokens,
    )
    await llm.check_available()

    logger.info("All models loaded. Server ready.")


@app.post("/api/tts/load")
async def load_tts_endpoint(request: Request):
    """Load (or switch to) a TTS engine. Caches previously loaded engines."""
    data = await request.json()
    engine = data.get("engine", config.tts_engine)

    valid_engines = ("piper", "xtts", "qwen3")
    if engine not in valid_engines:
        return JSONResponse(
            {"error": f"Unknown engine: {engine!r}. Use one of {valid_engines}"},
            status_code=400,
        )

    try:
        tts_instance = await _load_tts_engine(engine)
        return JSONResponse({
            "engine": engine,
            "sampleRate": tts_instance.sample_rate,
            "cached": engine in _tts_cache,
        })
    except Exception as e:
        logger.error(f"Failed to load TTS engine {engine!r}: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/reload")
async def reload_config():
    """Re-read config.py without reloading the models.

    A full restart costs ~a minute reloading Whisper, the LLM and the TTS model —
    none of which changed when you edited one line of Jugnu's prompt. This mutates
    the existing Config *in place* (rather than rebinding it) so every object
    already holding a reference — including live sessions — sees the new values.

    Applies immediately: voice description, tts_speed, VAD/barge-in thresholds.
    Applies to the next session: system_prompt, ollama_model (a live session keeps
    the prompt it started with, by design — changing it mid-conversation would
    make the transcript incoherent).
    """
    import dataclasses
    import importlib

    import server.config as config_module

    # Prompts are files now, so an edit to one is picked up here as well — the
    # whole point of moving them out of the code was making them quick to change.
    prompts.reload()

    try:
        importlib.reload(config_module)
        fresh = config_module.Config()
    except Exception as e:
        logger.error(f"reload failed: {e}")
        return JSONResponse({"error": f"config.py did not load: {e}"}, status_code=400)

    # access_token is deliberately not reloaded: it comes from the environment of
    # the running process, and silently dropping the gate would be a nasty surprise.
    keep = config.access_token
    for field in dataclasses.fields(fresh):
        setattr(config, field.name, getattr(fresh, field.name))
    config.access_token = keep

    # Push the cheap-to-change bits into every already-loaded TTS engine, so the
    # new voice and pace take effect without touching the 3.5GB model.
    for engine in _tts_cache.values():
        engine._speed = config.tts_speed
        if hasattr(engine, "_qwen3_instruct"):
            engine._qwen3_instruct = config.qwen3_voice_instruct

    logger.info(f"config reloaded (voice={config.qwen3_voice_instruct[:40]}…, "
                f"speed={config.tts_speed}, model={config.ollama_model})")
    return JSONResponse({
        "reloaded": True,
        "ollama_model": config.ollama_model,
        "tts_speed": config.tts_speed,
        "voice": config.qwen3_voice_instruct[:80],
        "note": "voice+speed live now; prompt and model apply to the next session",
    })


#: The review costs ~15s of local LLM. A parent reloads the page; the week does
#: not change while they do. Keyed by the window so a new day rebuilds by itself.
_review_cache: dict[str, dict] = {}


_ASSET = re.compile(r'(src|href)="(/(?:js|css)/[^"?]+)"')


@app.get("/")
async def kid_page():
    """index.html with a version stamped onto every script and stylesheet.

    `Cache-Control: no-store` is not enough on its own. Chrome ran a stale
    websocket.js in a brand-new tab with the header set and the file changed on
    disk — the missing method was simply absent from the class at runtime. The
    same thing had already cost an evening once with CSS on the phone, where
    there is no devtools and no way to force a reload.

    A changed URL is the only cache invalidation that cannot be ignored, so each
    asset carries its own mtime. Nothing to remember to bump.
    """
    page = pathlib.Path("frontend/index.html").read_text()

    def stamp(match: re.Match) -> str:
        attr, path = match.groups()
        try:
            mtime = int(pathlib.Path("frontend" + path).stat().st_mtime)
        except OSError:
            return match.group(0)
        return f'{attr}="{path}?v={mtime}"'

    return HTMLResponse(_ASSET.sub(stamp, page))


@app.get("/parent")
async def parent_page():
    """Registered before the StaticFiles mount so this path wins over /parent.html."""
    return FileResponse("frontend/parent.html")


@app.get("/api/review")
async def weekly_review(refresh: bool = False):
    """The week, read back. See server/review.py for what is counted vs judged."""
    key = datetime.date.today().isoformat()
    if refresh or key not in _review_cache:
        # Not config.ollama_model: that one is chosen for latency in conversation,
        # and it hallucinated safety flags when asked to read a week.
        judge = LLMClient(model=config.review_model, base_url=config.ollama_base_url)
        _review_cache.clear()
        _review_cache[key] = await review.build(judge, config.transcripts_dir)
    return JSONResponse(_review_cache[key])


@app.get("/api/memory")
async def read_memory():
    """What ChuChu remembers about him, for the parent to check."""
    return JSONResponse({
        "facts": memory.load_facts(config.memory_path),
        "max": memory._MAX_FACTS,
    })


@app.put("/api/memory")
async def write_memory(request: Request):
    """The parent's edit. Takes effect on his NEXT session — a conversation in
    progress keeps the memory it started with, the same as the system prompt."""
    data = await request.json()
    facts = data.get("facts")
    if not isinstance(facts, list):
        return JSONResponse({"error": "facts must be a list"}, status_code=400)
    try:
        return JSONResponse({"facts": memory.save_facts(config.memory_path, facts)})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/topics")
async def list_topics():
    """The catalogue plus what is running now, for the picker."""
    return JSONResponse({
        "current": topic.current(),
        "catalogue": [
            {"key": key, "title": title, "why": why}
            for key, (title, why) in topic.CATALOGUE.items()
        ],
    })


@app.post("/api/topics")
async def choose_topic(request: Request):
    """Set the week's topic. Resets the 7-day arc to day 1, by design."""
    data = await request.json()
    try:
        topic.set_topic(data.get("key", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"current": topic.current()})


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info(f"Client connected (tts={_active_tts_engine})")
    # A switched engine is invisible from the outside and looks exactly like a
    # broken bot — ChuChu went silent for a whole evening because /api/tts/load
    # had been called with xtts and nothing said so.
    if _active_tts_engine != config.tts_engine:
        logger.warning(f"TTS engine is {_active_tts_engine!r}, not the configured "
                       f"{config.tts_engine!r} — POST /api/tts/load to put it back")

    # Each connection gets its own VAD (has internal state) and LLM (separate conversation history)
    # STT and TTS are stateless and shared across connections
    session_vad = await asyncio.to_thread(
        VoiceActivityDetector,
        threshold=config.vad_threshold,
        silence_duration_ms=config.silence_duration_ms,
        sample_rate=config.sample_rate,
        chunk_size=config.chunk_size,
    )

    session_llm = LLMClient(
        model=config.ollama_model,
        base_url=config.ollama_base_url,
        system_prompt=config.system_prompt,
        max_turns=config.max_conversation_turns,
        max_sentences=config.max_sentences,
        max_reply_tokens=config.max_reply_tokens,
    )

    session = SessionManager(
        ws=ws,
        vad=session_vad,
        stt=stt,
        llm=session_llm,
        tts=_active_tts,
        config=config,
    )

    await session.start()

    # Tell client what sample rate to use for TTS playback. MUST come before the
    # opening line — the client cannot play audio it does not know the rate of.
    if _active_tts is not None:
        await ws.send_json({"type": "tts_config", "sampleRate": _active_tts.sample_rate})

    # ChuChu speaks first, rather than presenting a child with a silent screen
    # and the job of thinking of something to say.
    session.open_talk()

    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message["type"] == "websocket.receive":
                if "bytes" in message and message["bytes"]:
                    await session.handle_audio(message["bytes"])
                elif "text" in message and message["text"]:
                    data = json.loads(message["text"])
                    if data.get("type") == "config":
                        logger.info(f"Client config: {data}")
                    elif data.get("type") == "interrupt":
                        await session.handle_interrupt_from_client()
                    elif data.get("type") == "image":
                        # Base64 in a JSON frame rather than a binary one: binary
                        # on this socket is audio, and one shared meaning per
                        # frame type is worth more than the 33% overhead. The
                        # browser has already shrunk it to ~100KB.
                        try:
                            raw = base64.b64decode(data.get("data", ""))
                        except Exception:
                            logger.error("image frame was not valid base64")
                            continue
                        session.handle_image(raw)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        logger.info("Client disconnected")
        await session.finish()


# Serve frontend static files (must be last — catches all remaining routes)
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


# MUST be after the StaticFiles mount (so it wraps every route) and MUST be
# before the __main__ block below — uvicorn.run() blocks forever, so anything
# after it never executes when started as `python -m server.main`. Importing
# the module skips __main__, so unit tests cannot catch this; only a request
# against the running server can.
app.add_middleware(NoCache)      # innermost: strips StaticFiles' cache headers
app.add_middleware(TokenGate)    # outermost: nothing gets served unauthenticated


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port)
