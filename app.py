from __future__ import annotations

import base64
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import (CODECS, Cancelled, MediaError, RepairSettings, __version__, ffmpeg_version,
                  preview, probe, process, require_tools)
from core import analog
from core.restore import RestoreSettings

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
UPLOADS = ROOT / "work" / "uploads"
OUTPUTS = ROOT / "work" / "outputs"
UPLOADS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("FPV_PORT", "8765"))
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}", "127.0.0.1", "localhost", "testserver"}

app = FastAPI(title="FPV Cleaner", version=__version__)
executor = ThreadPoolExecutor(max_workers=1)  # one render at a time; renders use their own pool
scan_executor = ThreadPoolExecutor(max_workers=1)
files: dict[str, dict] = {}
jobs: dict[str, dict] = {}
lock = threading.Lock()


def _cleanup_uploads(max_age_h: float = 24.0):
    cutoff = time.time() - max_age_h * 3600
    for p in UPLOADS.glob("*"):
        try:
            if p.is_file() and p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


_cleanup_uploads()


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Reject DNS-rebinding (foreign Host) and cross-site requests (foreign Origin).

    Any web page you visit could otherwise POST to 127.0.0.1 - and /api/open accepts paths.
    """
    host = request.headers.get("host", "")
    if host not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Forbidden host"}, status_code=403)
    origin = request.headers.get("origin")
    if origin and origin.split("://", 1)[-1] not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Forbidden origin"}, status_code=403)
    if request.method not in ("GET", "HEAD") and request.url.path.startswith("/api/") \
            and request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return JSONResponse({"detail": "Forbidden"}, status_code=403)
    return await call_next(request)


class SettingsModel(BaseModel):
    sensitivity: float = Field(0.6, ge=0, le=1)
    mix: float = Field(1.0, ge=0, le=1)
    radius: int = Field(2, ge=1, le=4)
    align_tolerance: float = Field(0.5, ge=0, le=1)
    flow_quality: Literal["fast", "balanced", "high", "full"] = "balanced"
    chroma_repair: bool = True
    luma_repair: bool = False
    protect_osd: bool = True

    def native(self) -> RepairSettings:
        return RepairSettings(**self.model_dump())


class AnalogModel(BaseModel):
    replace_frames: bool = True
    repair: bool = True
    sensitivity: float = Field(0.5, ge=0, le=1)
    denoise: float = Field(0.4, ge=0, le=1)
    chroma_denoise: float = Field(0.3, ge=0, le=1)
    deinterference: float = Field(0.8, ge=0, le=1)
    deflicker: float = Field(0.8, ge=0, le=1)
    max_gap: int = Field(6, ge=1, le=12)
    flow_quality: Literal["fast", "balanced", "high", "full"] = "balanced"
    protect_osd: bool = True
    quality: Literal["standard", "high"] = "standard"

    def native(self) -> RestoreSettings:
        return RestoreSettings(**self.model_dump())


Mode = Literal["analog", "digital"]


class PreviewRequest(BaseModel):
    time: float = 0.0
    mode: Mode = "analog"
    settings: SettingsModel = SettingsModel()
    analog: AnalogModel = AnalogModel()


class ProcessRequest(BaseModel):
    mode: Mode = "analog"
    settings: SettingsModel = SettingsModel()
    analog: AnalogModel = AnalogModel()
    codec: Literal["prores", "h265", "h264", "ffv1"] = "prores"
    next_to_source: bool = True


class OpenRequest(BaseModel):
    path: str


def _jpg(img, quality=90) -> str:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def _register(path: Path, name: str, uploaded: bool) -> dict:
    try:
        info = probe(path)
    except MediaError as e:
        if uploaded:
            path.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read video: {e}")
    fid = uuid.uuid4().hex
    files[fid] = {"path": path, "name": name, "info": info, "uploaded": uploaded,
                  "scan": {"status": "queued", "progress": 0.0}, "model": None, "cancel": threading.Event()}
    scan_executor.submit(_run_scan, fid)
    default_mode = "analog" if info.height <= 576 else "digital"
    return {"id": fid, "name": name, "path": str(path) if not uploaded else None,
            "default_mode": default_mode, **info.public()}


def _run_scan(fid: str):
    f = files.get(fid)
    if f is None or f["cancel"].is_set():
        return
    f["scan"] = {"status": "scanning", "progress": 0.0}

    def progress(v):
        f["scan"]["progress"] = float(v)

    try:
        model = analog.build_model(f["info"], 0.5, progress, f["cancel"])
        f["model"] = model
        f["scan"] = {"status": "done", "progress": 1.0, **analog.timeline(model, f["info"].fps_float)}
    except Cancelled:
        f["scan"] = {"status": "cancelled", "progress": 0.0}
    except Exception as e:  # noqa: BLE001
        f["scan"] = {"status": "error", "progress": 0.0, "error": str(e)}


def _get_file(fid: str) -> dict:
    f = files.get(fid)
    if not f or not f["path"].exists():
        raise HTTPException(404, "Video not found. Open it again.")
    return f


@app.get("/api/health")
def health():
    try:
        require_tools()
        tools_ok, err = True, None
    except MediaError as e:
        tools_ok, err = False, str(e)
    from core import neural
    return {"ok": tools_ok, "error": err, "name": "FPV Cleaner", "version": __version__,
            "hq": neural.status(),
            "ffmpeg": ffmpeg_version() if tools_ok else None, "platform": platform.system(),
            "codecs": {k: v["label"] for k, v in CODECS.items()}}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "video.mp4").name
    suffix = Path(name).suffix.lower() or ".mp4"
    dest = UPLOADS / f"{uuid.uuid4().hex}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f, length=4 * 1024 * 1024)
    return _register(dest, name, uploaded=True)


@app.post("/api/open")
def open_path(req: OpenRequest):
    raw = req.path.strip().strip('"').strip("'")
    if raw.startswith("file://"):
        raw = raw[7:]
    p = Path(raw.replace("\\ ", " ")).expanduser()
    if not p.is_file():
        raise HTTPException(404, f"No file at {p}")
    return _register(p.resolve(), p.name, uploaded=False)


@app.delete("/api/files/{fid}")
def close_file(fid: str):
    f = files.pop(fid, None)
    if f:
        f["cancel"].set()
    if f and f["uploaded"]:
        busy = any(j.get("fid") == fid and j["status"] in ("queued", "processing") for j in jobs.values())
        if not busy:
            f["path"].unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/preview/{fid}")
def do_preview(fid: str, req: PreviewRequest):
    f = _get_file(fid)
    try:
        if req.mode == "analog":
            res = analog.preview(f["info"], req.time, req.analog.native(), f.get("model"))
        else:
            res = preview(f["info"], req.time, req.settings.native())
    except MediaError as e:
        raise HTTPException(422, str(e))
    imgs = res.pop("images")
    res["images"] = {k: _jpg(v, 92 if k in ("original", "repaired") else 85) for k, v in imgs.items()}
    return res


@app.get("/api/scan/{fid}")
def scan_status(fid: str):
    f = _get_file(fid)
    return f["scan"]


@app.post("/api/scan/{fid}/sensitivity")
def scan_reclassify(fid: str, sensitivity: float = 0.5):
    """Re-run frame classification at another sensitivity (cheap, no decode)."""
    f = _get_file(fid)
    m = f.get("model")
    if m is None:
        raise HTTPException(409, "Scan not finished yet")
    m.reclassify(float(np.clip(sensitivity, 0, 1)))
    f["scan"] = {"status": "done", "progress": 1.0, **analog.timeline(m, f["info"].fps_float)}
    return f["scan"]


def _output_path(f: dict, codec: str, next_to_source: bool) -> Path:
    ext = CODECS[codec]["ext"]
    stem = Path(f["name"]).stem
    folder = f["path"].parent if (next_to_source and not f["uploaded"]) else OUTPUTS
    if not os.access(folder, os.W_OK):
        folder = OUTPUTS
    out = folder / f"{stem}_cleaned{ext}"
    n = 2
    while out.exists() or out.with_name(out.stem + ".partial" + out.suffix).exists():
        out = folder / f"{stem}_cleaned-{n}{ext}"
        n += 1
    return out


def _run_job(job_id: str):
    job = jobs[job_id]
    f = files.get(job["fid"])
    if f is None:
        job.update(status="error", error="File was closed")
        return
    with lock:
        if job["cancel"].is_set():
            job.update(status="cancelled")
            return
        job.update(status="processing", started=time.time())

    def progress(v, fps, phase=None):
        job["progress"] = float(v)
        job["fps"] = float(fps)
        if phase:
            job["phase"] = phase

    try:
        if job["mode"] == "analog":
            model = f.get("model")  # scan may still be running: the render then scans itself
            result = analog.process(f["info"], Path(job["output"]), job["settings"], job["codec"], model,
                                    progress_cb=progress, cancel=job["cancel"])
        else:
            result = process(f["info"], Path(job["output"]), job["settings"], job["codec"],
                             progress_cb=progress, cancel=job["cancel"])
        job.update(status="done", progress=1.0, result=result)
    except Cancelled:
        job.update(status="cancelled")
    except Exception as e:  # noqa: BLE001
        job.update(status="error", error=str(e))
    finally:
        job["finished"] = time.time()


def _public(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("cancel", "settings")}


@app.post("/api/process/{fid}")
def do_process(fid: str, req: ProcessRequest):
    f = _get_file(fid)
    out = _output_path(f, req.codec, req.next_to_source)
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"id": job_id, "fid": fid, "status": "queued", "progress": 0.0, "fps": 0.0,
                    "created": time.time(), "output": str(out), "filename": out.name,
                    "next_to_source": out.parent != OUTPUTS, "codec": req.codec,
                    "mode": req.mode, "phase": None,
                    "settings": req.analog.native() if req.mode == "analog" else req.settings.native(),
                    "cancel": threading.Event(),
                    "frames": f["info"].frames}
    executor.submit(_run_job, job_id)
    return _public(jobs[job_id])


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    return _public(j)


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Job not found")
    j["cancel"].set()
    with lock:
        if j["status"] == "queued":
            j["status"] = "cancelled"
    return _public(j)


@app.get("/api/download/{job_id}")
def download(job_id: str):
    j = jobs.get(job_id)
    if not j or j.get("status") != "done":
        raise HTTPException(404, "Output not ready")
    path = Path(j["output"])
    if not path.exists():
        raise HTTPException(404, "Output file was moved or deleted")
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.post("/api/reveal/{job_id}")
def reveal(job_id: str):
    j = jobs.get(job_id)
    if not j or j.get("status") != "done":
        raise HTTPException(404, "Output not ready")
    path = Path(j["output"])
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "-R", str(path)])
        elif system == "Windows":
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path.parent)])
    except OSError as e:
        raise HTTPException(500, str(e))
    return {"ok": True}


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
