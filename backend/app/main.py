"""DeepScan API (one FastAPI service, port 7860).

Run locally:   uvicorn app.main:app --reload --port 7860   (from the backend folder)
Then open:     http://localhost:7860      (the frontend is served too)
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import time
from collections import defaultdict, deque

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import analyze, config
from .explain import ask, explain
from .faces import finder
from .models import registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("deepscan")

@asynccontextmanager
async def lifespan(_app):
    shutil.rmtree(config.TEMP_DIR, ignore_errors=True)
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    log.info("DeepScan ready. Models: %s. Face detector: %s.",
             ", ".join(f"{m['role']} v{m['version']}" for m in registry.info()) or "none", finder.ok)
    yield


app = FastAPI(title="DeepScan API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])

_jobs = asyncio.Semaphore(config.MAX_CONCURRENT_JOBS)
_waiting = 0


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


# ── fair-use limits (in memory; reset when the Space restarts) ─────────────
_hits: dict[tuple[str, str], deque] = defaultdict(deque)
_day = {"date": "", "count": 0}


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def _over_limit(request: Request, kind: str, per_hour: int) -> bool:
    if per_hour <= 0:
        return False
    now = time.time()
    q = _hits[(kind, _client_ip(request))]
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= per_hour:
        return True
    q.append(now)
    if len(_hits) > 20000:                      # keep memory bounded
        for k in [k for k, v in _hits.items() if not v or now - v[-1] > 3600]:
            _hits.pop(k, None)
    return False


def _explain_budget_left() -> bool:
    today = time.strftime("%Y-%m-%d")
    if _day["date"] != today:
        _day.update(date=today, count=0)
    if config.EXPLAIN_PER_DAY_TOTAL and _day["count"] >= config.EXPLAIN_PER_DAY_TOTAL:
        return False
    _day["count"] += 1
    return True


@app.get("/api/health")
def health():
    return {
        "status": "ok" if registry.ready() else "no_models",
        "models": registry.info(),
        "ensemble_weights": registry.weights,
        "model_errors": registry.errors,
        "face_detector": finder.ok,
        "groq_configured": bool(config.GROQ_API_KEY),
        "limits": {"image_mb": config.MAX_IMAGE_MB, "video_mb": config.MAX_VIDEO_MB,
                   "max_frames": config.MAX_FRAMES, "default_frames": config.DEFAULT_FRAMES},
        "queue": _waiting,
    }


@app.post("/api/analyse")
async def analyse(request: Request,
                  file: UploadFile = File(...),
                  mode: str = Form("ensemble"),
                  threshold: float = Form(config.DEFAULT_THRESHOLD),
                  frames: int = Form(config.DEFAULT_FRAMES)):
    global _waiting
    if not registry.ready():
        return _error(503, "No detection models are installed on the server. See backend/models/README.md.")
    if _over_limit(request, "scan", config.SCANS_PER_HOUR):
        return _error(429, f"You've reached {config.SCANS_PER_HOUR} scans this hour. Please try again a little later.")
    if mode not in ("ensemble", "scratch", "finetuned"):
        mode = "ensemble"
    threshold = min(0.95, max(0.05, threshold))
    frames = min(config.MAX_FRAMES, max(4, frames))

    # Quick reject before reading anything big.
    limit_any = max(config.MAX_IMAGE_MB, config.MAX_VIDEO_MB) * 1024 * 1024
    declared = int(request.headers.get("content-length") or 0)
    if declared > limit_any + 1024 * 1024:
        return _error(413, f"File too large. The limit is {config.MAX_VIDEO_MB} MB for videos and {config.MAX_IMAGE_MB} MB for photos.")

    # Copy the upload to disk in 1 MB chunks: memory use stays flat whatever the file size.
    suffix = Path(file.filename or "upload").suffix.lower()[:8]
    tmp = config.TEMP_DIR / f"{uuid.uuid4().hex}{suffix}"
    try:
        written = 0
        with open(tmp, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit_any:
                    return _error(413, f"File too large. The limit is {config.MAX_VIDEO_MB} MB.")
                out.write(chunk)
        if written == 0:
            return _error(400, "The file is empty.")
        try:
            kind = analyze.kind_of(tmp, file.filename or "")
        except analyze.AnalysisError as exc:
            return _error(415, str(exc))
        if kind == "image" and written > config.MAX_IMAGE_MB * 1024 * 1024:
            return _error(413, f"Photos can be up to {config.MAX_IMAGE_MB} MB. This one is {written / 1048576:.0f} MB.")

        _waiting += 1
        started = False
        try:
            async with _jobs:   # one heavy job at a time; others wait instead of crashing the server
                _waiting -= 1
                started = True
                if kind == "image":
                    result = await run_in_threadpool(analyze.analyse_image, tmp, file.filename or "image", mode, threshold)
                else:
                    result = await run_in_threadpool(analyze.analyse_video, tmp, file.filename or "video", mode, threshold, frames)
        finally:
            if not started:
                _waiting -= 1
        return result
    except analyze.AnalysisError as exc:
        return _error(422, str(exc))
    except Exception:
        log.exception("Analysis failed")
        return _error(500, "Something went wrong while scanning this file. The error has been logged on the server.")
    finally:
        await file.close()
        tmp.unlink(missing_ok=True)


@app.post("/api/explain")
async def explain_route(payload: dict, request: Request):
    result = payload.get("result")
    if not isinstance(result, dict) or "verdict" not in result:
        return _error(400, "Send the scan result as {\"result\": {...}}.")
    if _over_limit(request, "explain", config.EXPLAIN_PER_HOUR):
        return _error(429, "You've reached the hourly limit for explanations. The scan result itself is complete.")
    if not _explain_budget_left():
        return _error(429, "Explanations are paused for today because of high demand. The scan result itself is complete.")
    try:
        return await explain(result, str(payload.get("language", "English"))[:20])
    except RuntimeError as exc:
        return _error(502, str(exc))


@app.post("/api/ask")
async def ask_route(payload: dict, request: Request):
    result, question = payload.get("result"), str(payload.get("question", "")).strip()[:500]
    if not isinstance(result, dict) or not question:
        return _error(400, "Send {\"result\": {...}, \"question\": \"...\"}.")
    if _over_limit(request, "explain", config.EXPLAIN_PER_HOUR):
        return _error(429, "You've reached the hourly limit for questions. Try again in a little while.")
    if not _explain_budget_left():
        return _error(429, "Questions are paused for today because of high demand.")
    try:
        return {"answer": await ask(result, question, str(payload.get("language", "English"))[:20])}
    except RuntimeError as exc:
        return _error(502, str(exc))


# ── serve the frontend too, so localhost:7860 is the whole app ─────────────
if config.FRONTEND_DIR.exists():
    @app.get("/", include_in_schema=False)
    def _index():
        return FileResponse(config.FRONTEND_DIR / "index.html")

    @app.get("/app", include_in_schema=False)
    def _app():
        return FileResponse(config.FRONTEND_DIR / "app.html")

    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")

