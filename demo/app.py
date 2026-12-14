"""
app.py — DeltaSAT backend API (FastAPI, no-GEE edition).

Endpoints
---------
GET  /health                      → {ok, mock, mode}
GET  /coverage                    → GeoTIFF footprints + available years
                                    + gauge stations (drawn on the map)
GET  /stations                    → gauge stations (kept for compatibility)
POST /jobs         (JSON spec)    → queue an analysis job → {job_id,
                                    queue_position}; 422 bad spec, 429 busy
GET  /jobs/{id}                    → status, queue_position, log, results
GET  /jobs/{id}/file?path=...      → download an output file (png/pdf/csv/tif)
GET  /jobs/{id}/identify?lat=&lon= → per-season class, water frequency and
                                    lifespan at a map location

No Google Earth Engine and no user uploads: water-index GeoTIFFs come from
NTahsin/Ganges-Brahmaputra-Meghna-Hydro-morpho ("geotiffs") via demo/geodata.py,
water levels from the same repository ("meghna estuary") via demo/hydro.py.

Run:
    pip install -r requirements.txt
    uvicorn app:app --port 8000            # locally
    uvicorn app:app --host 0.0.0.0 --port 7860 --workers 1   # on a server

Hosting limits (environment variables, see DEPLOY.md): MAX_CONCURRENT_JOBS,
MAX_QUEUED_JOBS, JOB_TTL_HOURS, MAX_ROI_KM2, MAX_SEASONS, ALLOWED_ORIGINS.
"""
from __future__ import annotations
import json
import math
import os
import queue
import re
import shutil
import time
import uuid
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pipeline
import geodata
import hydro

MODE = os.getenv("MOCK_MODE", "auto").strip().lower()   # auto | 0 | 1
app = FastAPI(title="DeltaSAT backend")

# Pages and API share one origin, so cross-origin access is only needed when
# another site calls this API. ALLOWED_ORIGINS="https://a.org,https://b.org"
# narrows it; the default keeps the earlier open behaviour.
_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")
            if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])

JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Public-hosting limits (all optional; defaults suit a small shared server).
# Jobs wait in one queue and at most MAX_CONCURRENT_JOBS run at a time, so a
# burst of visitors slows the site down instead of exhausting its memory.
# Jobs live in this process's memory: run ONE uvicorn worker.
# --------------------------------------------------------------------------- #
def _env_num(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


MAX_CONCURRENT_JOBS = max(1, int(_env_num("MAX_CONCURRENT_JOBS", 1)))
MAX_QUEUED_JOBS = max(1, int(_env_num("MAX_QUEUED_JOBS", 10)))
JOB_TTL_HOURS = _env_num("JOB_TTL_HOURS", 24)      # results kept this long
MAX_ROI_KM2 = _env_num("MAX_ROI_KM2", 0)            # 0 = no area limit
MAX_SEASONS = int(_env_num("MAX_SEASONS", 0))       # 0 = no year-span limit
MAX_SPEC_BYTES = 100_000
MAX_ROI_VERTICES = 500
_JOB_ID = re.compile(r"^[0-9a-f]{12}$")

_QUEUE: "queue.Queue[str]" = queue.Queue()
_WAITING: list[str] = []          # queued job ids, oldest first


def _bad(msg: str, code: int = 422):
    raise HTTPException(code, msg)


def _ring_area_km2(ring) -> float:
    """Approximate area of a lon/lat ring (local equirectangular projection;
    accurate to well under 1 % for areas the size of the estuary)."""
    lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
    kx, ky = 111.320 * math.cos(lat0), 110.574
    pts = [(p[0] * kx, p[1] * ky) for p in ring]
    s = sum(x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))
    return abs(s) / 2


def _validate(spec) -> None:
    """Reject malformed or oversized job specs before they are queued."""
    if not isinstance(spec, dict):
        _bad("the job must be a JSON object")
    if len(json.dumps(spec)) > MAX_SPEC_BYTES:
        _bad("the job description is too large", 413)

    analyses = spec.get("analyses", ["intertidal"])
    if (not isinstance(analyses, list) or not analyses
            or any(a not in pipeline.ANALYSES for a in analyses)):
        _bad("analyses must be a list drawn from: "
             + ", ".join(pipeline.ANALYSES))

    years = spec.get("years")
    if years is not None:
        if (not isinstance(years, list) or len(years) != 2 or any(
                y is not None and (not isinstance(y, (int, float))
                                   or not 1950 <= y <= 2100) for y in years)):
            _bad("years must be [first, last], e.g. [1997, 2018]")
        y0, y1 = years
        if y0 is not None and y1 is not None:
            if y0 > y1:
                _bad("the first year is after the last year")
            if MAX_SEASONS and (y1 - y0 + 1) > MAX_SEASONS:
                _bad(f"this server runs at most {MAX_SEASONS} seasons per "
                     f"job; choose a shorter year range")

    roi = spec.get("roi")
    if roi is None:
        if MAX_ROI_KM2:
            _bad("this server needs a drawn area (whole-region runs are "
                 "switched off); draw an area on the map")
        return
    try:
        assert isinstance(roi, dict) and roi.get("type") == "Polygon"
        ring = roi["coordinates"][0]
        assert isinstance(ring, list) and 4 <= len(ring) <= MAX_ROI_VERTICES
        for p in ring:
            assert isinstance(p, list) and len(p) >= 2
            lon, lat = float(p[0]), float(p[1])
            assert math.isfinite(lon) and math.isfinite(lat)
            assert -180 <= lon <= 180 and -90 <= lat <= 90
    except (AssertionError, KeyError, IndexError, TypeError, ValueError):
        _bad("roi must be a GeoJSON Polygon in WGS84 with 4–"
             f"{MAX_ROI_VERTICES} points")
    if MAX_ROI_KM2:
        area = _ring_area_km2(ring)
        if area > MAX_ROI_KM2:
            _bad(f"the drawn area is about {area:,.0f} km²; this server "
                 f"accepts up to {MAX_ROI_KM2:,.0f} km². Draw a smaller area.")


def _worker():
    while True:
        job_id = _QUEUE.get()
        try:
            with _LOCK:
                if job_id in _WAITING:
                    _WAITING.remove(job_id)
                job = JOBS.get(job_id)
                spec = job["spec"] if job else None
            if spec is not None:
                _run_job(job_id, spec)
        finally:
            _QUEUE.task_done()


def _cleanup_once(now: float | None = None) -> int:
    """Delete finished jobs (memory + files) older than JOB_TTL_HOURS, and
    job folders left on disk by an earlier server run. Data caches
    (_geodata, _hydro) are never touched."""
    now = now or time.time()
    ttl = JOB_TTL_HOURS * 3600
    removed = 0
    with _LOCK:
        old = [jid for jid, j in JOBS.items()
               if j["status"] in ("done", "error")
               and now - j.get("finished", now) > ttl]
        for jid in old:
            JOBS.pop(jid, None)
        active = set(JOBS)
    root = pipeline.WORK_ROOT
    if root.is_dir():
        for d in root.iterdir():
            if (d.is_dir() and _JOB_ID.match(d.name) and d.name not in active
                    and now - d.stat().st_mtime > ttl):
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
    return removed


def _janitor():
    while True:
        time.sleep(max(60.0, min(900.0, JOB_TTL_HOURS * 3600 / 4)))
        try:
            _cleanup_once()
        except Exception:
            pass        # never let cleanup take the server down


for _ in range(MAX_CONCURRENT_JOBS):
    threading.Thread(target=_worker, daemon=True, name="deltasat-job").start()
if JOB_TTL_HOURS > 0:
    threading.Thread(target=_janitor, daemon=True,
                     name="deltasat-cleanup").start()


def _log(job_id):
    def add(msg):
        with _LOCK:
            JOBS[job_id]["log"].append(str(msg))
    return add


@app.get("/health")
def health():
    mock = True if MODE == "1" else (False if MODE == "0"
                                     else not pipeline.toolkit_available())
    return {"ok": True, "mode": MODE, "mock": mock,
            "toolkit_dir": os.getenv("TOOLKIT_DIR", "") or None}


@app.get("/coverage")
def coverage():
    """Data region for the Leaflet map: GeoTIFF footprints (+ years,
    scene counts) and the tide-gauge stations with water-level readings."""
    try:
        return {"ok": True,
                "geotiff": geodata.coverage(log=lambda m: None),
                "stations": hydro.station_table(log=lambda m: None)}
    except Exception as exc:
        raise HTTPException(503, f"data coverage unavailable: {exc}")


@app.get("/stations")
def stations():
    try:
        return {"ok": True, "stations": hydro.station_table()}
    except Exception as exc:
        raise HTTPException(503, f"hydro database unreachable: {exc}")


def _run_job(job_id, spec):
    with _LOCK:
        JOBS[job_id]["status"] = "running"
    try:
        res = pipeline.run_job(job_id, spec, _log(job_id))
        with _LOCK:
            JOBS[job_id]["results"] = res
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["finished"] = time.time()
    except Exception as exc:
        with _LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["log"].append(f"FATAL: {exc}")
            JOBS[job_id]["finished"] = time.time()


@app.post("/jobs")
async def create_job(spec: dict):
    """Start an analysis job. The spec is a plain JSON body — no file uploads;
    GeoTIFFs and water levels are fetched by the backend. ``roi`` is an
    optional GeoJSON Polygon every analysis is clipped to."""
    _validate(spec)
    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        if len(_WAITING) >= MAX_QUEUED_JOBS:
            raise HTTPException(429, "The server is busy: "
                                f"{len(_WAITING)} analyses are already "
                                "waiting. Please try again in a few minutes.")
        _WAITING.append(job_id)
        JOBS[job_id] = {"status": "queued", "log": [], "results": {},
                        "spec": spec, "created": time.time()}
    _QUEUE.put(job_id)
    return {"job_id": job_id, "queue_position": _queue_position(job_id)}


def _queue_position(job_id: str) -> int:
    """1 = next to start; 0 = not waiting (running or finished)."""
    with _LOCK:
        return _WAITING.index(job_id) + 1 if job_id in _WAITING else 0


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    with _LOCK:
        j = JOBS.get(job_id)
        if not j:
            raise HTTPException(404, "unknown job")
        results = {a: _rewrite(job_id, r) for a, r in j["results"].items()}
        pos = _WAITING.index(job_id) + 1 if job_id in _WAITING else 0
        return {"job_id": job_id, "status": j["status"],
                "queue_position": pos,
                "log": list(j["log"]), "results": results}


def _rewrite(job_id, r: dict) -> dict:
    root = (pipeline.WORK_ROOT / job_id).resolve()

    def rel(p):
        try:
            return (f"/jobs/{job_id}/file?path="
                    f"{Path(p).resolve().relative_to(root).as_posix()}")
        except Exception:
            return None

    out = {**r}
    if "files" in r:
        out["files"] = [rel(p) for p in r.get("files", [])]
    if "layers" in r:
        out["layers"] = [{**ly, "png": rel(ly.get("png"))}
                         for ly in r.get("layers", []) if ly.get("png")]
    return out


@app.get("/jobs/{job_id}/identify")
def job_identify(job_id: str, lat: float, lon: float):
    """Map click: per-season class / water frequency / lifespan at a point."""
    with _LOCK:
        if job_id not in JOBS:
            raise HTTPException(404, "unknown job")
    try:
        return pipeline.identify(job_id, lat, lon)
    except Exception as exc:
        raise HTTPException(500, f"identify failed: {exc}")


@app.get("/jobs/{job_id}/file")
def job_file(job_id: str, path: str):
    root = (pipeline.WORK_ROOT / job_id).resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(str(target))


app.mount("/", StaticFiles(directory=str(Path(__file__).resolve().parent),
                           html=True), name="site")
