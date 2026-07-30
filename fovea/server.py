"""The demo server: one page, one WebSocket, one engine.

    uv run uvicorn fovea.server:app --port 8465

Engine runs in a worker thread (its own asyncio loop) so metered perception
calls can never stall the UI stream.
"""

import asyncio
import pathlib
import threading

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .config import cfg
from .engine import Engine
from .events import EventBus
from .ledger import SessionGuard
from .memo import get_memo
from .perception import RealPerception

UI = pathlib.Path(__file__).resolve().parent / "ui" / "index.html"
MEDIA = pathlib.Path(__file__).resolve().parent.parent / "media"

app = FastAPI(title="fovea")

if MEDIA.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/media", StaticFiles(directory=MEDIA), name="media")


def _media_url(video: dict) -> str | None:
    """Local media file for a video, if present (ambient clip window)."""
    name = video.get("media_file")
    if name and (MEDIA / name).exists():
        return f"/media/{name}"
    return None

bus = EventBus()
guard = SessionGuard(cfg.session_cap_cents)
_engine: Engine | None = None
_active: dict = {"run": None}
_lock = threading.Lock()


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(memo=get_memo(), perception=RealPerception(), bus=bus, guard=guard)
    return _engine


@app.on_event("startup")
async def _startup():
    bus.attach_loop(asyncio.get_running_loop())


class AskBody(BaseModel):
    question: str
    budget_cents: float | None = None
    compare: bool = False
    no_recall: bool = False


# The auto-demo: a story arc over the seed corpus — cold looks, then memory
# paying off, then cross-video reasoning. Runs one question at a time.
DEMO_QUESTIONS = [
    "Who bullies the rabbit at the start of Big Buck Bunny, and how?",
    "How does the rabbit get revenge on the animals that bullied it?",
    "What traps or weapons does the rabbit build, exactly?",
    "What kind of world is Elephants Dream set in — describe its mood.",
    "Who are the two characters in Elephants Dream, and what happens between them at the end?",
    "How do the endings of the two films differ in tone?",
]

_stream = {"on": False}


class StreamBody(BaseModel):
    budget_cents: float | None = None
    questions: list[str] | None = None


@app.post("/api/stream")
async def api_stream(body: StreamBody):
    if _stream["on"]:
        return JSONResponse({"error": "a question stream is already running"}, status_code=409)
    with _lock:
        if _active["run"]:
            return JSONResponse({"error": "a run is active — wait for it to finish"},
                                status_code=409)
    try:
        e = engine()
    except Exception as ex:
        return JSONResponse({"error": f"engine init failed: {ex}"}, status_code=500)
    questions = [q for q in (body.questions or DEMO_QUESTIONS) if q.strip()][:12]
    budget = body.budget_cents
    _stream["on"] = True

    def work():
        import time as _t
        bus.emit("stream_start", "system", {"total": len(questions)})
        try:
            for i, q in enumerate(questions):
                if not _stream["on"]:
                    break
                claimed = False
                while _stream["on"] and not claimed:  # wait out any manual ask
                    with _lock:
                        if not _active["run"]:
                            _active["run"] = f"stream_{i}"
                            claimed = True
                    if not claimed:
                        _t.sleep(1)
                if not claimed:
                    break
                bus.emit("stream_next", "system", {"i": i + 1, "total": len(questions),
                                                   "question": q})
                try:
                    asyncio.run(e.ask(q, budget))
                except Exception as ex:
                    bus.emit("error", "system", {"where": "stream", "error": str(ex)[:200]})
                finally:
                    bus.emit("idle", "system", {})
                    with _lock:
                        _active["run"] = None
                _t.sleep(4)  # a breath between questions so viewers can read the final
        finally:
            _stream["on"] = False
            bus.emit("stream_done", "system", {})

    threading.Thread(target=work, daemon=True).start()
    return {"ok": True, "total": len(questions)}


@app.post("/api/stream/stop")
async def api_stream_stop():
    _stream["on"] = False
    return {"ok": True}


def _run_in_thread(coro_factory):
    def work():
        try:
            asyncio.run(coro_factory())
        finally:
            bus.emit("idle", "system", {})   # emit BEFORE releasing the lock —
            with _lock:                       # else a fast next POST races the
                _active["run"] = None         # stale idle re-enabling buttons

    threading.Thread(target=work, daemon=True).start()


@app.post("/api/ask")
async def api_ask(body: AskBody):
    q = body.question.strip()
    if not q:
        return JSONResponse({"error": "empty question"}, status_code=400)
    with _lock:
        if _active["run"]:
            return JSONResponse({"error": "a run is already active"}, status_code=409)
        _active["run"] = "pending"
    try:
        e = engine()
    except Exception as ex:
        with _lock:
            _active["run"] = None
        return JSONResponse({"error": f"engine init failed: {ex}"}, status_code=500)
    if body.compare:
        lo = max(1.0, round((body.budget_cents or 30.0) / 10.0))
        hi = body.budget_cents or 30.0
        _run_in_thread(lambda: e.compare(q, budgets=(lo, hi)))
        return {"mode": "compare", "budgets": [lo, hi]}
    _run_in_thread(lambda: e.ask(q, body.budget_cents, use_recall=not body.no_recall))
    return {"mode": "ask", "budget_cents": body.budget_cents or cfg.default_budget_cents}


@app.post("/api/reset")
async def api_reset():
    """Start fresh: forget all learning (keep indexed videos). Refused mid-run."""
    with _lock:
        if _active["run"]:
            return JSONResponse({"error": "a run is active — wait for it to finish"},
                                status_code=409)
    get_memo().reset_learning()
    bus.clear_history()
    bus.emit("fresh", "system", {})
    return {"ok": True}


@app.get("/api/graph")
async def api_graph():
    return get_memo().graph_snapshot()


@app.get("/api/state")
async def api_state():
    m = get_memo()
    videos = m.videos()
    for v in videos:
        v["media_url"] = _media_url(v)
    return {
        "videos": videos,
        "coverage": {v["id"]: m.coverage(v["id"]) for v in videos},
        "session": m.session_totals(),
        "counterfactual": m.eager_counterfactual(),
        "session_cap_cents": cfg.session_cap_cents,
        "session_spent_cents": guard.spent_cents,
        "active": _active["run"] is not None,
        "prices": {
            "analyze_per_min": cfg.prices.analyze_per_min,
            "search_call": cfg.prices.search_call,
            "index_per_min": cfg.prices.index_per_min,
            "est_kinds": list(cfg.prices.est_kinds),
        },
    }


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    snap, q = bus.subscribe_with_history(400)
    try:
        for ev in snap:
            await sock.send_text(ev.to_json())
        await sock.send_text('{"type":"live","run":"system","payload":{},"spent_cents":0,"t":0}')
        while True:
            ev = await q.get()
            await sock.send_text(ev.to_json())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        bus.unsubscribe(q)


@app.get("/")
async def index():
    return FileResponse(UI)
