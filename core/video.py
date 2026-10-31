from __future__ import annotations

import os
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
from .repair import Frame, OsdTracker, RepairSettings, damage_score, repair_frame


class Cancelled(RuntimeError):
    pass


# ------------------------------------------------------------------ preview

ACCENT_BGR = np.array([53, 255, 202], np.float32)  # #caff35


def seek_time(frame_index: int, fps: float) -> float:
    """Seek half a frame before the wanted frame, so the first decoded frame is exactly it."""
    return 0.0 if frame_index <= 0 else (frame_index - 0.5) / fps


def _up(m: np.ndarray, shape) -> np.ndarray:
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def preview(info: VideoInfo, time_s: float, s: RepairSettings, max_width: int = 2560) -> dict:
    fps = info.fps_float
    r = max(1, int(s.radius))
    time_s = float(np.clip(time_s, 0.0, max(info.duration - 1.0 / fps, 0.0)))
    target = int(round(time_s * fps))
    first = max(0, target - r)
    planes, _ = read_frames(info, start=seek_time(first, fps), count=target - first + r + 1)
    if not planes:
        raise MediaError("Could not decode frames at this position")
    frames = [Frame(p, info, i) for i, p in enumerate(planes)]
    c = int(min(target - first, len(frames) - 1))
    cur = frames[c]
    refs = [f for f in frames if f is not cur and abs(f.index - c) <= r]
    t0 = time.perf_counter()
    res = repair_frame(cur, refs, s, debug=True)
    ms = (time.perf_counter() - t0) * 1000.0

    orig = to_bgr8(cur.planes, info, max_width)
    fixed = to_bgr8(res.planes, info, max_width)
    dbg = res.debug or {}
    mask = _up(dbg.get("mask", np.zeros(info.chroma_size[::-1], np.float32)), orig.shape)
    if "luma_mask" in dbg:
        mask = np.maximum(mask, _up(dbg["luma_mask"], orig.shape))
    overlay = orig.astype(np.float32)
    a = np.clip(mask * 0.75, 0, 0.75)[..., None]
    overlay = (overlay * (1 - a) + ACCENT_BGR * a).astype(np.uint8)
    diff = np.clip(cv2.absdiff(fixed, orig).astype(np.float32) * 6.0, 0, 255).astype(np.uint8)

    def gray(m):
        return cv2.cvtColor(np.clip(_up(m, orig.shape) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    return {
        "frame": int(round(time_s * fps)),
        "time": time_s,
        "refs": int(dbg.get("refs", 0)),
        "repaired_percent": 100.0 * res.repaired_fraction,
        "repair_ms": ms,
        "images": {
            "original": orig, "repaired": fixed, "overlay": overlay, "diff": diff,
            "confidence": gray(dbg.get("confidence", np.zeros(1))) if "confidence" in dbg else orig * 0,
            "osd": gray(dbg.get("osd", np.zeros(1))) if "osd" in dbg else orig * 0,
        },
    }


# ------------------------------------------------------------------ analysis

def analyse(info: VideoInfo, s: RepairSettings, samples: int = 48, width: int = 480) -> dict:
    """Motion-compensated damage estimate on evenly spaced low-res samples."""
    fps = info.fps_float
    if info.duration <= 3.0 / fps:
        return {"samples": 0, "timeline": [], "mean": 0.0, "peak": 0.0, "suspect_percent": 0.0}
    s = replace(s, radius=1, mix=1.0, luma_repair=False, flow_quality="full")
    n = int(min(samples, max(3, info.frames // 3)))
    margin = 1.5 / fps
    times = np.linspace(margin, max(margin, info.duration - 2 * margin), n)

    def one(t: float):
        try:
            planes, sinfo = read_frames(info, start=max(0.0, t - 1.0 / fps), count=3, width=width)
        except MediaError:
            return None
        if len(planes) < 2:
            return None
        frames = [Frame(p, sinfo, i) for i, p in enumerate(planes)]
        cur = frames[1] if len(frames) > 2 else frames[-1]
        res = repair_frame(cur, frames, s, debug=True)
        return {"time": float(t), "score": damage_score(res.debug)}

    with ThreadPoolExecutor(max_workers=3) as ex:
        results = [x for x in ex.map(one, times) if x is not None]
    if not results:
        return {"samples": 0, "timeline": [], "mean": 0.0, "peak": 0.0, "suspect_percent": 0.0}
    scores = np.array([x["score"] for x in results])
    return {
        "samples": len(results),
        "timeline": results,
        "mean": float(scores.mean()),
        "peak": float(scores.max()),
        "peak_time": float(results[int(scores.argmax())]["time"]),
        "suspect_percent": float(100.0 * np.mean(scores > 0.002)),
    }


# ------------------------------------------------------------------ full render

def _put(q: queue.Queue, item, stop: threading.Event):
    while True:
        try:
            q.put(item, timeout=0.25)
            return True
        except queue.Full:
            if stop.is_set():
                return False


def default_workers(info: VideoInfo) -> int:
    n = max(1, min(6, (os.cpu_count() or 2) // 2))
    if info.width * info.height > 2_600_000:  # 4K-class: memory per in-flight frame grows
        n = min(n, 3)
    return n


def process(info: VideoInfo, output: Path, s: RepairSettings, codec: str,
            progress_cb=None, cancel: threading.Event | None = None, workers: int | None = None) -> dict:
    """Decode -> repair (several frames in parallel) -> encode.

    Decoder and encoder run on their own threads; frames are repaired by a small pool and
    written strictly in order. Output goes to a .partial file and is renamed on success,
    so a failed or cancelled job never leaves a file that looks complete.
    """
    r = max(1, int(s.radius))
    workers = workers or default_workers(info)
    tmp = output.with_name(output.stem + ".partial" + output.suffix)
    stop = threading.Event()
    errors: list[BaseException] = []
    in_q: queue.Queue = queue.Queue(maxsize=2 * r + 2 * workers + 2)
    out_q: queue.Queue = queue.Queue(maxsize=8)
    dec = Decoder(info)
    enc = Encoder(info, tmp, codec)
    stats = {"written": 0, "repaired_frames": 0, "repaired_area": 0.0}
    tracker = OsdTracker()

    def reader():
        try:
            i = 0
            while not stop.is_set():
                p = dec.read()
                if p is None:
                    break
                f = Frame(p, info, i)
                f.warm(s.flow_quality)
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
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="repair")

    buf: deque[Frame] = deque()
    pending: deque = deque()
    next_c = 0
    done = 0
    started = time.perf_counter()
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
        """Hand finished frames to the writer, in order, until at most `limit` remain."""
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
            if res.repaired_fraction > 0.0005:
                stats["repaired_frames"] += 1
                stats["repaired_area"] += res.repaired_fraction
            if not _put(out_q, res.planes, stop):
                check()
            done += 1
            now = time.perf_counter()
            if progress_cb and now - last_report > 0.3:
                last_report = now
                progress_cb(min(0.995, done / max(info.frames, done + 1)), done / max(now - started, 1e-6))

    def submit(c: int):
        base = buf[0].index
        cur = buf[c - base]
        refs = [f for f in buf if f is not cur and abs(f.index - c) <= r]
        pending.append(pool.submit(repair_frame, cur, refs, s, tracker))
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
            while buf[-1].index - next_c >= r:
                submit(next_c)
                next_c += 1
                while buf and buf[0].index < next_c - r:
                    buf.popleft()
        check()
        while buf and next_c <= buf[-1].index:  # tail: one-sided references
            submit(next_c)
            next_c += 1
            while buf and buf[0].index < next_c - r:
                buf.popleft()
        drain(0)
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

    elapsed = time.perf_counter() - started
    if progress_cb:
        progress_cb(1.0, stats["written"] / max(elapsed, 1e-6))
    return {
        "frames": stats["written"],
        "repaired_frames": stats["repaired_frames"],
        "mean_repaired_area_percent": 100.0 * stats["repaired_area"] / max(stats["repaired_frames"], 1),
        "elapsed": elapsed,
        "fps": stats["written"] / max(elapsed, 1e-6),
        "workers": workers,
        "settings": asdict(s),
        "codec": codec,
    }
