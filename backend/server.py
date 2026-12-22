"""Web server for Karaoke Track Maker."""

from __future__ import annotations

import mimetypes
import os
import re
import threading
import time
import uuid
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route

from backend.separator import (
    get_ffmpeg_exe,
    is_demucs_available,
    separate_demucs,
    separate_fast_dsp,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_HTML = BASE_DIR / "frontend" / "index.html"
JOBS_DIR = BASE_DIR / "jobs_data"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _safe_stem_name(filename: str) -> str:
    stem = Path(filename or "song").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "song"


def _update_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(fields)


def _run_job(
    job_id: str,
    input_path: Path,
    instrumental_path: Path,
    vocals_path: Path,
    mode: str,
    strength: float,
) -> None:
    def on_progress(pct: int, msg: str) -> None:
        _update_job(job_id, progress=pct, message=msg)

    try:
        _update_job(job_id, status="processing", progress=5, message="Starting separation...")
        use_ai = mode == "ai" or (mode == "auto" and is_demucs_available())
        if use_ai:
            meta = separate_demucs(
                input_path,
                instrumental_path,
                vocals_path,
                progress_cb=on_progress,
            )
        else:
            meta = separate_fast_dsp(
                input_path,
                instrumental_path,
                vocals_path,
                strength=strength,
                progress_cb=on_progress,
            )

        _update_job(
            job_id,
            status="done",
            progress=100,
            message="Karaoke track ready!",
            engine=meta.get("engine"),
            duration_sec=meta.get("duration_sec"),
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            progress=0,
            message=str(exc),
        )


async def index(request: Request) -> HTMLResponse:
    return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))


async def capabilities(request: Request) -> JSONResponse:
    ffmpeg_ok = False
    try:
        ffmpeg_ok = Path(get_ffmpeg_exe()).exists()
    except Exception:
        ffmpeg_ok = False

    return JSONResponse(
        {
            "demucs_available": is_demucs_available(),
            "ffmpeg_ready": ffmpeg_ok,
        }
    )


async def create_job(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "No audio file uploaded."}, status_code=400)

    mode = str(form.get("mode", "auto")).lower()
    if mode not in {"auto", "ai", "fast"}:
        mode = "auto"

    output_format = str(form.get("output_format", "mp3")).lower()
    if output_format not in {"mp3", "wav"}:
        output_format = "mp3"

    try:
        strength = float(form.get("strength", "0.92"))
    except ValueError:
        strength = 0.92

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    orig_name = getattr(upload, "filename", "song.mp3") or "song.mp3"
    base_name = _safe_stem_name(orig_name)
    orig_ext = Path(orig_name).suffix.lower() or ".mp3"
    input_path = job_dir / f"original{orig_ext}"
    instrumental_path = job_dir / f"{base_name}_karaoke.{output_format}"
    vocals_path = job_dir / f"{base_name}_vocals.{output_format}"

    data = await upload.read()
    if not data:
        return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)
    input_path.write_bytes(data)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": orig_name,
            "base_name": base_name,
            "mode": mode,
            "output_format": output_format,
            "status": "queued",
            "progress": 0,
            "message": "Queued...",
            "engine": None,
            "duration_sec": None,
            "created_at": time.time(),
            "files": {
                "original": str(input_path),
                "instrumental": str(instrumental_path),
                "vocals": str(vocals_path),
            },
        }

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, instrumental_path, vocals_path, mode, strength),
        daemon=True,
    )
    thread.start()

    return JSONResponse({"job_id": job_id, "status": "queued"})


async def get_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"error": "Job not found."}, status_code=404)
        payload = {
            "job_id": job["job_id"],
            "filename": job["filename"],
            "mode": job["mode"],
            "output_format": job["output_format"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "engine": job["engine"],
            "duration_sec": job["duration_sec"],
            "urls": {
                "original": f"/api/stream/{job_id}/original",
                "instrumental": f"/api/stream/{job_id}/instrumental",
                "vocals": f"/api/stream/{job_id}/vocals",
            },
        }
    return JSONResponse(payload)


async def stream_stem(request: Request) -> FileResponse | JSONResponse:
    job_id = request.path_params["job_id"]
    stem = request.path_params["stem"]
    if stem not in {"original", "instrumental", "vocals"}:
        return JSONResponse({"error": "Invalid stem."}, status_code=400)

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"error": "Job not found."}, status_code=404)
        file_path = Path(job["files"][stem])

    if not file_path.exists():
        return JSONResponse({"error": "File not ready yet."}, status_code=404)

    media_type, _ = mimetypes.guess_type(str(file_path))
    download = request.query_params.get("download") == "1"
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{file_path.name}"'

    return FileResponse(
        path=str(file_path),
        media_type=media_type or "application/octet-stream",
        headers=headers,
    )


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/capabilities", capabilities, methods=["GET"]),
    Route("/api/process", create_job, methods=["POST"]),
    Route("/api/jobs/{job_id}", get_job, methods=["GET"]),
    Route("/api/stream/{job_id}/{stem}", stream_stem, methods=["GET"]),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8088"))
    uvicorn.run(app, host="127.0.0.1", port=port)
