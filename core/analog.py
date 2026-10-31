"""Pipeline for the restore engine (analog mode): clip scan, preview, two-pass render."""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from .media import Decoder, Encoder, MediaError, VideoInfo, read_frames, to_bgr8
from .deflicker import Deflicker, DeflickerSettings, radius_for
from .restore import ClipModel, RestoreSettings, RFrame, restore_frame
from .video import ACCENT_BGR, Cancelled, _put, _up, default_workers, seek_time


def _hq_setup(info: VideoInfo, s: RestoreSettings):
    """(hq_active, settings for restore_frame, refine hook). In HQ the classical grain step
    is replaced by FastDVDnet afterwards, so it's switched off for restore_frame."""
    if s.quality != "high":
        return False, s, None
    from . import neural
    st = neural.status()
    if not st["available"]:
        raise MediaError("High quality needs PyTorch: " + st["reason"])
    return True, replace(s, denoise=0.0), neural.rife_estimate_hook(info)


# ------------------------------------------------------------------ scan

def build_model(info: VideoInfo, sensitivity: float = 0.5, progress_cb=None,
                cancel: threading.Event | None = None) -> ClipModel:
    """One decode pass over the clip: frame quality, static layer, interference stripes."""
    model = ClipModel(info.frames)
    dec = Decoder(info)
    last = 0.0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled("Cancelled")
            p = dec.read()
            if p is None:
                break
            model.add(p, info)
            now = time.perf_counter()
            if progress_cb and now - last > 0.3:
                last = now
                progress_cb(min(0.99, model.n / max(info.frames, model.n + 1)))
        rc = dec.proc.wait()
        if rc != 0 and model.n == 0:
            raise MediaError("Decoder failed: " + (dec.error_text() or f"exit {rc}"))
    finally:
        dec.close()
    model.finish(sensitivity)
    if progress_cb:
        progress_cb(1.0)
    return model


def timeline(model: ClipModel, fps: float, max_bars: int = 400) -> dict:
    """Downsampled per-frame damage for the UI (max of each bucket)."""
    sc = model.scan
    n = len(sc.suspect)
    if n == 0:
        return {"frames": 0, "bars": [], "suspect": 0, "severe": 0}
    badness = np.maximum(sc.score, np.where(sc.noise > 1.0, sc.noise * 1.5, 0))
    badness = np.where(sc.suspect, np.maximum(badness, 2.0), np.minimum(badness, 1.9))
    edges = np.linspace(0, n, min(max_bars, n) + 1).astype(int)
    bars = []
    for a, b in zip(edges[:-1], edges[1:]):
        b = max(b, a + 1)
        k = a + int(np.argmax(badness[a:b]))
        bars.append({"time": k / fps, "score": float(badness[k]), "bad": bool(sc.suspect[a:b].any()),
                     "severe": bool(sc.severe[a:b].any())})
    return {"frames": n, "bars": bars, "suspect": int(sc.suspect.sum()), "severe": int(sc.severe.sum()),
            "stripes": model.stripes, "static_layer": model.prior is not None,
            "first_bad": [k / fps for k in np.flatnonzero(sc.suspect)[:200]]}


# ------------------------------------------------------------------ preview

def preview(info: VideoInfo, time_s: float, s: RestoreSettings, model: ClipModel | None = None,
            max_width: int = 2560) -> dict:
    """Restore one frame. Frame flags come from a scan of the surrounding window (exact
    frame alignment with the full scan isn't guaranteed after seeking); the static layer
    and stripe frequency come from the full clip scan when it exists."""
    fps = info.fps_float
    g = max(1, int(s.max_gap))
    time_s = float(np.clip(time_s, 0.0, max(info.duration - 1.0 / fps, 0.0)))
    dr = radius_for(fps) if s.deflicker > 0 else 0
    reach = g + 3
    target = int(round(time_s * fps))
    first = max(0, target - reach - dr)
    raw, _ = read_frames(info, start=seek_time(first, fps), count=target - first + reach + dr + 1)
    if not raw:
        raise MediaError("Could not decode frames at this position")
    planes = raw
    if dr:
        dfl = Deflicker(info, DeflickerSettings(strength=s.deflicker, radius=dr), model.prior if model is not None else None)
        planes = []
        for p in raw:
            planes += dfl.push(p)
        planes += dfl.flush()
    c = int(min(target - first, len(planes) - 1))

    local = ClipModel(len(planes))
    local.stride = 1
    for p in planes:
        local.add(p, info)
    local.finish(s.sensitivity)
    stripes = model.stripes if model is not None else local.stripes
    prior = model.prior if model is not None else None
    sc = local.scan

    frames = [RFrame(p, info, i, stripes, s.deinterference) for i, p in enumerate(planes)]
    P = sc.nearest_good(c, -1, g)
    F = sc.nearest_good(c, 1, g)
    hq, s_run, refine = _hq_setup(info, s)
    osd_ref = model.osd_ref if model is not None else None

    def run(k: int, dbg: bool):
        Pk = sc.nearest_good(k, -1, g)
        Fk = sc.nearest_good(k, 1, g)
        clean = all(j is None or not sc.suspect[j] for j in (Pk, Fk))
        return restore_frame(frames[k], frames[Pk] if Pk is not None else None, frames[Fk] if Fk is not None else None,
                             bool(sc.suspect[k]), bool(sc.severe[k]), s_run, prior, debug=dbg,
                             osd_ref=osd_ref, refine=refine, refs_clean=clean)

    t0 = time.perf_counter()
    res = run(c, True)
    if hq:
        from . import neural
        den = neural.StreamDenoiser(info, s.denoise, prior)
        # Denoise needs the repaired neighbours t-2..t+2 (mirrored at the clip ends).
        lo, hi = max(0, c - 2), min(len(frames) - 1, c + 2)
        outs = []
        for k in range(lo, hi + 1):
            outs += den.push(res.planes if k == c else run(k, False).planes)
        if len(outs) <= c - lo:
            outs += den.flush()
        res.planes = outs[c - lo]
    ms = (time.perf_counter() - t0) * 1000.0

    orig = to_bgr8(raw[c], info, max_width)
    fixed = to_bgr8(res.planes, info, max_width)
    dbg = res.debug or {}
    mask = _up(dbg["mask"], orig.shape) if "mask" in dbg else np.zeros(orig.shape[:2], np.float32)
    a = np.clip(mask * 0.75, 0, 0.75)[..., None]
    overlay = (orig.astype(np.float32) * (1 - a) + ACCENT_BGR * a).astype(np.uint8)
    diff = np.clip(cv2.absdiff(fixed, orig).astype(np.float32) * 4.0, 0, 255).astype(np.uint8)

    def gray(m):
        return cv2.cvtColor(np.clip(_up(m, orig.shape) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    est = dbg.get("estimate")
    return {
        "frame": int(round(time_s * fps)),
        "time": time_s,
        "action": res.action,
        "suspect": bool(sc.suspect[c]),
        "refs": int((P is not None) + (F is not None)),
        "ref_offsets": [None if P is None else P - c, None if F is None else F - c],
        "repaired_percent": 100.0 * res.damaged_fraction,
        "stripes": bool(frames[c].had_stripes),
        "repair_ms": ms,
        "quality": "high" if hq else "standard",
        "images": {
            "original": orig, "repaired": fixed, "overlay": overlay, "diff": diff,
            "estimate": to_bgr8(est, info, max_width) if est is not None else orig,
            "confidence": gray(dbg["confidence"]) if "confidence" in dbg else orig * 0,
            "osd": gray(dbg["osd"]) if "osd" in dbg else orig * 0,
        },
    }


# ------------------------------------------------------------------ render

def process(info: VideoInfo, output: Path, s: RestoreSettings, codec: str, model: ClipModel | None = None,
            progress_cb=None, cancel: threading.Event | None = None, workers: int | None = None) -> dict:
    """Pass 1 (if no model yet): scan. Pass 2: decode -> restore in parallel -> encode."""
    t_start = time.perf_counter()
    if model is None:
        model = build_model(info, s.sensitivity,
                            (lambda v: progress_cb(0.3 * v, 0.0, "scanning")) if progress_cb else None, cancel)
        span = (0.3, 0.7)
        sc = model.scan
    else:
        span = (0.0, 1.0)
        sc = model.scanner.classify(s.sensitivity)  # local copy: the UI may reclassify meanwhile
    hq, s_run, refine = _hq_setup(info, s)
    den = None
    if hq:
        from . import neural
        den = neural.StreamDenoiser(info, s.denoise, model.prior)
    n_scan = len(sc.suspect)
    g = max(1, int(s.max_gap))
    workers = workers or default_workers(info)
    tmp = output.with_name(output.stem + ".partial" + output.suffix)
    stop = threading.Event()
    errors: list[BaseException] = []
    in_q: queue.Queue = queue.Queue(maxsize=2 * g + 2 * workers + 4)
    out_q: queue.Queue = queue.Queue(maxsize=8)
    dec = Decoder(info)
    enc = Encoder(info, tmp, codec)
    stats = {"written": 0, "replaced": 0, "repaired": 0}

    def flags(i: int) -> tuple[bool, bool]:
        if i < n_scan:
            return bool(sc.suspect[i]), bool(sc.severe[i])
        return False, False

    def good(i: int) -> bool:
        return i < n_scan and not sc.suspect[i]

    def reader():
        try:
            i = 0
            dfl = Deflicker(info, DeflickerSettings(strength=s.deflicker, radius=radius_for(info.fps_float)),
                            model.prior) if s.deflicker > 0 else None
            done_reading = False
            while not stop.is_set() and not done_reading:
                p = dec.read()
                if p is None:
                    ready = dfl.flush() if dfl is not None else []
                    done_reading = True
                else:
                    ready = dfl.push(p) if dfl is not None else [p]
                for q in ready:
                    f = RFrame(q, info, i, model.stripes, s.deinterference)
                    if not _put(in_q, f, stop):
                        return
                    i += 1
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            stop.set()
        finally:
            _put(in_q, None, stop)

    def writer():
        try:
            while True:
                try:
                    item = out_q.get(timeout=0.25)
                except queue.Empty:
                    if stop.is_set():
                        return
                    continue
                if item is None:
                    return
                enc.write(item)
                stats["written"] += 1
        except BrokenPipeError:
            errors.append(MediaError("Encoder stopped: " + (enc.error_text() or "broken pipe")))
            stop.set()
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            stop.set()

    t_read = threading.Thread(target=reader, name="decode", daemon=True)
    t_write = threading.Thread(target=writer, name="encode", daemon=True)
    t_read.start()
    t_write.start()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="restore")
    buf: deque[RFrame] = deque()
    pending: deque = deque()
    next_c = 0
    done = 0
    render_start = time.perf_counter()
    last_report = 0.0
    ok = False

    def check():
        if errors:
            raise errors[0]
        if cancel is not None and cancel.is_set():
            raise Cancelled("Cancelled")
        if stop.is_set():
            raise MediaError("Processing stopped")

    def drain(limit: int):
        nonlocal done, last_report
        while len(pending) > limit:
            fut = pending.popleft()
            while True:
                check()
                try:
                    res = fut.result(timeout=0.25)
                    break
                except TimeoutError:
                    continue
            if res.action == "replaced":
                stats["replaced"] += 1
            elif res.action == "corrected":
                stats["corrected"] = stats.get("corrected", 0) + 1
            elif res.action == "repaired" and res.damaged_fraction > 0.001:
                stats["repaired"] += 1
            for ready in (den.push(res.planes) if den is not None else [res.planes]):
                if not _put(out_q, ready, stop):
                    check()
            done += 1
            now = time.perf_counter()
            if progress_cb and now - last_report > 0.3:
                last_report = now
                frac = min(0.995, done / max(info.frames, done + 1))
                progress_cb(span[0] + span[1] * frac, done / max(now - render_start, 1e-6), "restoring")

    def submit(c: int):
        base = buf[0].index
        cur = buf[c - base]
        P = F = None
        if c < n_scan:
            jp = sc.nearest_good(c, -1, g)
            jf = sc.nearest_good(c, 1, g)
            if jp is not None and jp >= base:
                P = buf[jp - base]
            if jf is not None and jf - base < len(buf):
                F = buf[jf - base]
        sus, sev = flags(c)
        clean = all(f is None or not flags(f.index)[0] for f in (P, F))
        pending.append(pool.submit(restore_frame, cur, P, F, sus, sev, s_run, model.prior, False, model.osd_ref, refine,
                                   clean))
        drain(2 * workers)

    try:
        while True:
            check()
            try:
                f = in_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if f is None:
                break
            buf.append(f)
            while buf[-1].index - next_c >= g:
                submit(next_c)
                next_c += 1
                while buf and buf[0].index < next_c - g:
                    buf.popleft()
        check()
        while buf and next_c <= buf[-1].index:
            submit(next_c)
            next_c += 1
            while buf and buf[0].index < next_c - g:
                buf.popleft()
        drain(0)
        if den is not None:
            for ready in den.flush():
                if not _put(out_q, ready, stop):
                    check()
        if not _put(out_q, None, stop):
            check()
        t_write.join()
        check()
        drc = dec.proc.wait()
        if drc != 0:
            raise MediaError("Decoder failed: " + (dec.error_text() or f"exit {drc}"))
        rc = enc.finish()
        if rc != 0:
            raise MediaError("Encoder failed: " + (enc.error_text() or f"exit {rc}"))
        if stats["written"] == 0:
            raise MediaError("No frames were decoded")
        tmp.replace(output)
        ok = True
    finally:
        stop.set()
        for fut in pending:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        dec.close()
        if not ok:
            enc.kill()
            tmp.unlink(missing_ok=True)
        enc.close()
        t_read.join(timeout=2)
        t_write.join(timeout=2)

    elapsed = time.perf_counter() - t_start
    if progress_cb:
        progress_cb(1.0, stats["written"] / max(elapsed, 1e-6), "done")
    return {
        "frames": stats["written"],
        "replaced_frames": stats["replaced"],
        "corrected_frames": stats.get("corrected", 0),
        "repaired_frames": stats["repaired"],
        "elapsed": elapsed,
        "fps": stats["written"] / max(elapsed, 1e-6),
        "workers": workers,
        "stripes": model.stripes,
        "quality": "high" if hq else "standard",
        "settings": asdict(s),
        "codec": codec,
    }
