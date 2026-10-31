"""Temporal chroma/luma repair for digital FPV breakup.

Works directly on the source YUV planes. Chroma is processed at its native
(subsampled) resolution, which is both faster and avoids any up/down sampling
of untouched pixels. All thresholds are expressed in 8-bit code values so they
behave the same for 8, 10 and 12-bit sources.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .media import Planes, VideoInfo


@dataclass
class RepairSettings:
    sensitivity: float = 0.6       # how small an anomaly is still treated as damage
    mix: float = 1.0               # how much of the reconstruction is blended in
    radius: int = 2                # frames on each side used as references
    align_tolerance: float = 0.5   # how much warp residual is still accepted as "aligned"
    flow_quality: str = "balanced" # fast | balanced | high | full
    chroma_repair: bool = True
    luma_repair: bool = False
    protect_osd: bool = True


FLOW_PRESETS = {
    "fast": (0.35, cv2.DISOPTICAL_FLOW_PRESET_FAST),
    "balanced": (0.5, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
    "high": (0.75, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
    "full": (1.0, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
}

_tls = threading.local()
_grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_grid_lock = threading.Lock()


def _dis(preset: int):
    cache = getattr(_tls, "dis", None)
    if cache is None:
        cache = _tls.dis = {}
    if preset not in cache:
        cache[preset] = cv2.DISOpticalFlow_create(preset)
    return cache[preset]


def _grid(h: int, w: int):
    key = (h, w)
    with _grid_lock:
        g = _grid_cache.get(key)
        if g is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            g = _grid_cache[key] = (xx, yy)
            if len(_grid_cache) > 8:
                _grid_cache.pop(next(iter(_grid_cache)))
        return g


class Frame:
    """A decoded frame plus lazily computed derived data (cached, reused by every window)."""

    __slots__ = ("planes", "info", "index", "scale", "_c3", "_gray", "_thumb", "_yf")

    def __init__(self, planes: Planes, info: VideoInfo, index: int):
        self.planes = planes
        self.info = info
        self.index = index
        self.scale = float(1 << (info.bits - 8))
        self._c3 = None
        self._gray: dict[float, np.ndarray] = {}
        self._thumb = None
        self._yf = None

    @property
    def c3(self) -> np.ndarray:
        """(ch, cw, 3) float32 in 8-bit units: [luma at chroma res, U, V]."""
        if self._c3 is None:
            cw, ch = self.info.chroma_size
            y = self.planes.y.astype(np.float32) / self.scale
            yc = y if (cw, ch) == (self.info.width, self.info.height) else cv2.resize(y, (cw, ch), interpolation=cv2.INTER_AREA)
            self._c3 = np.dstack([yc, self.planes.u.astype(np.float32) / self.scale,
                                  self.planes.v.astype(np.float32) / self.scale])
        return self._c3

    @property
    def yf(self) -> np.ndarray:
        if self._yf is None:
            self._yf = self.planes.y.astype(np.float32) / self.scale
        return self._yf

    def gray(self, scale: float) -> np.ndarray:
        g = self._gray.get(scale)
        if g is None:
            y8 = (self.planes.y >> (self.info.bits - 8)).astype(np.uint8) if self.info.bits > 8 else self.planes.y
            if scale < 0.999:
                y8 = cv2.resize(y8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            g = self._gray[scale] = np.ascontiguousarray(y8)
        return g

    @property
    def thumb(self) -> np.ndarray:
        if self._thumb is None:
            self._thumb = cv2.resize(self.gray(0.25 if self.info.width > 640 else 1.0), (64, 36), interpolation=cv2.INTER_AREA)
        return self._thumb

    def warm(self, flow_quality: str):
        """Precompute everything the repair needs (called from the decoder thread)."""
        _ = self.c3, self.thumb
        self.gray(_flow_scale(self.info, flow_quality))


def _flow_scale(info: VideoInfo, quality: str) -> float:
    scale = FLOW_PRESETS.get(quality, FLOW_PRESETS["balanced"])[0]
    # Small frames (analysis, SD DVR): flow at full size, but never below ~320 px wide.
    return float(min(1.0, max(scale, 320.0 / max(info.width, 1))))


def scene_compatible(a: Frame, b: Frame) -> bool:
    """Scene-cut guard on 64x36 thumbnails: histogram correlation + mean abs difference."""
    ta, tb = a.thumb, b.thumb
    h1 = cv2.calcHist([ta], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([tb], [0], None, [32], [0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    mad = float(np.mean(cv2.absdiff(ta, tb)))
    return corr >= 0.45 and mad < 48.0


def _resize_flow(flow: np.ndarray, w: int, h: int) -> np.ndarray:
    fh, fw = flow.shape[:2]
    if (fw, fh) == (w, h):
        return flow
    out = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
    out[..., 0] *= w / fw
    out[..., 1] *= h / fh
    return out


def _sobel_mag(img: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)  # float32: no overflow


class OsdTracker:
    """Temporal persistence for the OSD mask, safe for frames repaired in parallel.

    OSD stays put while false detections flicker, so a pixel seen as OSD over the last
    few frames stays protected even if this frame's detector missed it. Each frame
    publishes its raw mask, then blends in the masks of the frames before it (waiting
    briefly for them if another worker is still on them).
    """

    def __init__(self, window: int = 6, decay: float = 0.65):
        self.window = window
        self.weights = [(1 - decay) * decay ** k for k in range(window + 1)]
        self._raw: dict[int, np.ndarray] = {}
        self._cv = threading.Condition()
        self._first: int | None = None

    def publish(self, index: int, mask: np.ndarray):
        with self._cv:
            if self._first is None or index < self._first:
                self._first = index
            self._raw[index] = mask
            for k in [k for k in self._raw if k < index - 4 * self.window]:
                self._raw.pop(k, None)
            self._cv.notify_all()

    def persistent(self, index: int, mask: np.ndarray) -> np.ndarray:
        lo = max(self._first or 0, index - self.window)
        with self._cv:
            self._cv.wait_for(lambda: all(k in self._raw or k < index - 4 * self.window
                                          for k in range(lo, index)), timeout=20.0)
            acc = np.zeros_like(mask)
            wsum = 0.0
            for k in range(index, lo - 1, -1):
                m = mask if k == index else self._raw.get(k)
                if m is None or m.shape != mask.shape:
                    continue
                w = self.weights[index - k]
                acc += w * m
                wsum += w
        p = acc / max(wsum, 1e-6)
        return np.maximum(mask, np.clip((p - 0.35) / 0.3, 0.0, 1.0))


@dataclass
class RepairResult:
    planes: Planes
    repaired_fraction: float       # share of chroma pixels changed noticeably
    debug: dict | None = None      # chroma-resolution float maps 0..1


def _osd_mask(cur: Frame, refs: Sequence[Frame], warped_y: np.ndarray | None,
              motion: np.ndarray | None) -> np.ndarray:
    """Screen-space overlay detection at chroma resolution, 0..1.

    1. Static-in-screen: the pixel matches the *unwarped* neighbours clearly better than
       the motion-compensated ones while the scene moves (flow > 1.5 px), and it carries
       an edge. That is burned-in OSD / goggle overlay.
    2. Fallback for still shots: bright, low-saturation, high-contrast glyphs.
    """
    c = cur.c3
    yc = c[..., 0]
    edge = _sobel_mag(yc)
    sat = np.hypot(c[..., 1] - 128.0, c[..., 2] - 128.0)
    white = 200.0 if cur.info.color_range == "tv" else 215.0
    glyph = (yc > white) & ((sat < 20.0) | (yc > white + 22.0)) & (edge > 70.0)
    if refs and motion is not None and warped_y is not None:
        still = np.zeros(yc.shape, np.float32)
        for r in refs:
            still = np.maximum(still, np.abs(r.c3[..., 0] - yc))
        moved = _median(np.abs(warped_y - yc[None]))
        glyph |= (still < 8.0) & (moved > still + 8.0) & (motion > 1.5) & (edge > 40.0)
    m = glyph.astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        keep = np.zeros(n, np.uint8)
        keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= 3).astype(np.uint8) * 255
        m = keep[lab]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)  # dark outlines, anti-aliasing
    return m.astype(np.float32) / 255.0


def _median(stack: np.ndarray) -> np.ndarray:
    """Median over axis 0 for small n via a min/max sorting network (much faster than
    np.median, which partitions). Even n returns the mean of the two middle values."""
    n = stack.shape[0]
    if n == 1:
        return stack[0].copy()
    if n == 2:
        return (stack[0] + stack[1]) * 0.5
    v = [stack[i] for i in range(n)]
    for rnd in range(n):  # odd-even transposition sort
        for i in range(rnd % 2, n - 1, 2):
            a, b = v[i], v[i + 1]
            v[i], v[i + 1] = np.minimum(a, b), np.maximum(a, b)
    return v[n // 2].copy() if n % 2 else (v[n // 2 - 1] + v[n // 2]) * 0.5


def _robust_consensus(stack: np.ndarray, align_w: np.ndarray):
    """Median start + one reweighting pass. stack: (n,h,w,c) with c = 1 or 2.

    Returns consensus (h,w,c), support (sum of weights of agreeing refs), spread and the
    per-reference weights (n,h,w).
    """
    two = stack.shape[-1] == 2

    def dist(ref):
        if two:
            return np.hypot(stack[..., 0] - ref[None, ..., 0], stack[..., 1] - ref[None, ..., 1])
        return np.abs(stack[..., 0] - ref[None, ..., 0])

    med = _median(stack)
    k = align_w * np.clip(1.5 - dist(med) * 0.125, 0.0, 1.0)  # full weight within 4, zero beyond 12
    ks = k.sum(axis=0)
    num = np.einsum("nhw,nhwc->hwc", k, stack)
    cons = np.where(ks[..., None] > 1e-3, num / np.maximum(ks, 1e-4)[..., None], med)
    d = dist(cons)
    spread = np.sqrt((k * d * d).sum(axis=0) / np.maximum(ks, 1e-4))
    return cons, ks, spread, k


def _bidirectional_conf(refs: Sequence[Frame], index: int, uv: np.ndarray, k: np.ndarray) -> np.ndarray | float:
    """Damage is a one-frame event: past and future must both back the reconstruction.

    In occlusions/disocclusions only one side sees the right content, so either one side
    drops out locally or the two sides disagree. Both lower confidence. Near clip ends or
    scene cuts (only one side available at all) a flat penalty applies instead.
    """
    past = [i for i, r in enumerate(refs) if r.index < index]
    fut = [i for i, r in enumerate(refs) if r.index > index]
    if not past or not fut:
        return 0.75

    def side(ids):
        ks = k[ids].sum(axis=0)
        mean = np.einsum("nhw,nhwc->hwc", k[ids], uv[ids]) / np.maximum(ks, 1e-4)[..., None]
        return ks / len(ids), mean

    fp, mp = side(past)
    ff, mf = side(fut)
    presence = np.clip(np.minimum(fp, ff) * 2.5, 0.0, 1.0)  # each side needs ~40 % of its refs
    gap = np.hypot(mp[..., 0] - mf[..., 0], mp[..., 1] - mf[..., 1])
    agree = np.clip(1.0 - (gap - 5.0) / 8.0, 0.0, 1.0)
    return presence * agree


def _cleanup(weight: np.ndarray) -> np.ndarray:
    """Drop isolated pixels, close small gaps, feather edges."""
    m8 = np.clip(weight * 255.0 + 0.5, 0, 255).astype(np.uint8)
    m8 = cv2.medianBlur(m8, 3)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    w = m8.astype(np.float32) / 255.0
    return np.maximum(w, cv2.GaussianBlur(w, (0, 0), 0.8) * 0.9) if w.any() else w


def _to_int(arr: np.ndarray, scale: float, bits: int, dtype) -> np.ndarray:
    hi = (1 << bits) - 1
    return np.clip(np.rint(arr * scale), 0, hi).astype(dtype)


def repair_frame(cur: Frame, refs: Sequence[Frame], s: RepairSettings,
                 osd_tracker: OsdTracker | None = None, debug: bool = False) -> RepairResult:
    info = cur.info
    cw, ch = info.chroma_size
    usable = [r for r in refs if r is not cur and scene_compatible(cur, r)]

    def passthrough():
        if osd_tracker is not None:
            osd_tracker.publish(cur.index, np.zeros((ch, cw), np.float32))
        dbg = None
        if debug:
            z = np.zeros((ch, cw), np.float32)
            dbg = {"mask": z, "confidence": z, "osd": z, "refs": len(usable)}
        return RepairResult(cur.planes, 0.0, dbg)

    if not usable or s.mix <= 0 or not (s.chroma_repair or s.luma_repair):
        return passthrough()

    fscale = _flow_scale(info, s.flow_quality)
    preset = FLOW_PRESETS.get(s.flow_quality, FLOW_PRESETS["balanced"])[1]
    dis = _dis(preset)
    g_cur = cur.gray(fscale)
    xx, yy = _grid(ch, cw)
    c_cur = cur.c3

    tol = 3.0 + 15.0 * float(np.clip(s.align_tolerance, 0, 1))
    warped, align, valids, flows, mags = [], [], [], [], []
    for r in usable:
        flow = dis.calc(g_cur, r.gray(fscale), None)  # cur(x) ~ ref(x + flow)
        flows.append(flow)
        fc = _resize_flow(flow, cw, ch)
        mx, my = xx + fc[..., 0], yy + fc[..., 1]
        w = cv2.remap(r.c3, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = ((mx >= -0.5) & (mx <= cw - 0.5) & (my >= -0.5) & (my <= ch - 0.5)).astype(np.float32)
        # Alignment check on luma: blurred warp residual. Large residual = occlusion/bad flow.
        res = cv2.GaussianBlur(np.abs(w[..., 0] - c_cur[..., 0]), (0, 0), 1.2)
        align.append(np.clip((2.0 * tol - res) / tol, 0.0, 1.0) * valid)
        valids.append(valid)
        warped.append(w)
        mags.append(cv2.magnitude(fc[..., 0], fc[..., 1]))
    stack = np.stack(warped)
    align_w = np.stack(align)

    # Where the current frame's luma is itself damaged, the residual check above rejects
    # every reference. If references from both sides agree with each other, trust them.
    # Only in luma-repair mode: in default (chroma-only) mode luma is intact under damage,
    # and this fallback would also accept fast flat objects whose flow failed (it would
    # paint them with the background behind them).
    sides = {np.sign(r.index - cur.index) for r in usable}
    if s.luma_repair and len(usable) >= 2 and len(sides) == 2:
        med_y = _median(stack[..., 0])
        for i in range(len(usable)):
            dev = cv2.GaussianBlur(np.abs(stack[i, ..., 0] - med_y), (0, 0), 1.2)
            # Capped below 1: agreement among neighbours is weaker evidence than a direct match.
            agree = np.clip((2.0 * tol - dev) / tol, 0.0, 1.0) * valids[i] * (0.85 if len(usable) > 2 else 0.7)
            align_w[i] = np.maximum(align_w[i], agree)

    cons_uv, support, spread, k = _robust_consensus(stack[..., 1:3], align_w)
    conf = np.clip((support - 0.6) / 0.9, 0.0, 1.0) * np.clip(1.0 - (spread - 3.0) / 9.0, 0.0, 1.0)
    conf *= _bidirectional_conf(usable, cur.index, stack[..., 1:3], k)

    sens = float(np.clip(s.sensitivity, 0, 1))
    d = np.hypot(c_cur[..., 1] - cons_uv[..., 0], c_cur[..., 2] - cons_uv[..., 1])
    trigger = 24.0 - 16.0 * sens
    soft = np.clip((d - trigger) / 10.0, 0.0, 1.0)
    weight = _cleanup(soft * conf)

    osd = None
    if not s.protect_osd and osd_tracker is not None:
        osd_tracker.publish(cur.index, np.zeros((ch, cw), np.float32))
    if s.protect_osd:
        motion = _median(np.stack(mags))
        osd = _osd_mask(cur, usable, stack[..., 0], motion)
        if osd_tracker is not None:
            osd_tracker.publish(cur.index, osd)
            osd = osd_tracker.persistent(cur.index, osd)
        weight *= 1.0 - osd

    mix = float(np.clip(s.mix, 0, 1))
    alpha = weight * mix
    out_u, out_v = cur.planes.u, cur.planes.v
    changed = 0.0
    if s.chroma_repair:
        sel = alpha > 1e-3
        changed = float(np.mean(alpha > 0.05))
        if sel.any():
            a = alpha[sel]
            out_u = cur.planes.u.copy()
            out_v = cur.planes.v.copy()
            cu, cv_ = c_cur[..., 1][sel], c_cur[..., 2][sel]
            out_u[sel] = _to_int(cu + a * (cons_uv[..., 0][sel] - cu), cur.scale, info.bits, info.dtype)
            out_v[sel] = _to_int(cv_ + a * (cons_uv[..., 1][sel] - cv_), cur.scale, info.bits, info.dtype)

    out_y = cur.planes.y
    luma_alpha = None
    has_past = any(r.index < cur.index for r in usable)
    has_future = any(r.index > cur.index for r in usable)
    if s.luma_repair and has_past and has_future and soft.any():
        out_y, luma_alpha = _repair_luma(cur, usable, flows, soft, osd, s, mix, sens)

    dbg = None
    if debug:
        dbg = {"mask": alpha, "confidence": conf, "osd": osd if osd is not None else np.zeros_like(conf),
               "refs": len(usable)}
        if luma_alpha is not None:
            dbg["luma_mask"] = luma_alpha
    return RepairResult(Planes(out_y, out_u, out_v), changed, dbg)


def _repair_luma(cur: Frame, refs: Sequence[Frame], flows, chroma_soft, osd, s: RepairSettings, mix: float, sens: float):
    """Conservative full-res luma repair, only where chroma also flags damage.

    Luma can't be checked against the (possibly damaged) current frame, so alignment is
    judged by agreement between past and future references instead.
    """
    info = cur.info
    h, w = info.height, info.width
    xx, yy = _grid(h, w)
    ys = []
    for r, flow in zip(refs, flows):
        f = _resize_flow(flow, w, h)
        ys.append(cv2.remap(r.yf, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    stack = np.stack(ys)[..., None]
    cons, support, spread, _ = _robust_consensus(stack, np.ones(stack.shape[:3], np.float32))
    cons = cons[..., 0]
    need = max(2.0, 0.6 * len(refs))
    conf = np.clip((support - 1.0) / (need - 1.0 + 1e-3), 0.0, 1.0) * np.clip(1.0 - (spread - 4.0) / 10.0, 0.0, 1.0)

    d = np.abs(cur.yf - cons)
    # Lower bar than chroma: luma is only touched where chroma already flags damage.
    soft = np.clip((d - (20.0 - 12.0 * sens)) / 14.0, 0.0, 1.0)
    gate = cv2.resize(chroma_soft, (w, h), interpolation=cv2.INTER_LINEAR)
    gate = cv2.dilate(np.clip(gate * 2.0, 0, 1), np.ones((7, 7), np.uint8))
    a = _cleanup(soft * conf * gate) * mix * 0.85
    if osd is not None:
        a *= 1.0 - cv2.resize(osd, (w, h), interpolation=cv2.INTER_LINEAR)
    sel = a > 1e-3
    out = cur.planes.y
    if sel.any():
        out = cur.planes.y.copy()
        yf = cur.yf
        out[sel] = _to_int(yf[sel] + a[sel] * (cons[sel] - yf[sel]), cur.scale, info.bits, info.dtype)
    return out, cv2.resize(a, info.chroma_size, interpolation=cv2.INTER_AREA)


def damage_score(debug: dict) -> float:
    """Share of the frame flagged as damage with confidence (0..1)."""
    m = debug["mask"]
    return float(np.mean(m > 0.25))
