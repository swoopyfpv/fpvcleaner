"""Colour and brightness flicker correction (analog hue shifts, colour bands, luma flicker).

Analog transmission often damages a frame's *colour* without damaging its *detail*: the
chroma vector gets rotated/scaled (hue shifts, e.g. orange trees turning green or pink),
horizontal rainbow bands get added, and brightness pumps from frame to frame. Replacing
content would cost sharpness, so this stage keeps every pixel's own detail and only maps
its colour and brightness back onto what the neighbouring frames agree on:

1. At low resolution, the ±R neighbouring frames are aligned to the current frame
   (DIS optical flow on contrast-normalised luma, so the flicker itself can't mislead it).
2. Their per-pixel median is the reference: robust as long as most neighbours are fine.
3. A local linear colour model is fitted (guided-filter style): reference ≈ A·cur + b,
   with a 2x2 matrix A for chroma (covers hue rotation, saturation and tint) and a gain/
   offset for luma, in overlapping windows, regularised toward "no change".
4. The smooth parameter fields are upsampled and applied to the full-resolution frame,
   only where the correction is clearly larger than estimation noise.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .media import Planes, VideoInfo

LOW_W = 192


@dataclass
class DeflickerSettings:
    strength: float = 0.8      # 0 = off
    radius: int = 4            # neighbours on each side used as reference
    window: float = 0.14       # fitting window, fraction of the frame width


def radius_for(fps: float) -> int:
    """About ±0.1 s of neighbours: 3 at 25-30 fps, 6 at 60 fps."""
    return int(np.clip(round(0.1 * fps), 3, 8))


class _Low:
    """Low-res float views of a frame (8-bit units)."""

    __slots__ = ("y", "uv", "norm", "index")

    def __init__(self, planes: Planes, info: VideoInfo, index: int):
        sc = float(1 << (info.bits - 8))
        h = max(16, int(round(info.height * LOW_W / info.width)))
        self.y = cv2.resize(planes.y.astype(np.float32) / sc, (LOW_W, h), interpolation=cv2.INTER_AREA)
        u = cv2.resize(planes.u.astype(np.float32) / sc, (LOW_W, h), interpolation=cv2.INTER_AREA)
        v = cv2.resize(planes.v.astype(np.float32) / sc, (LOW_W, h), interpolation=cv2.INTER_AREA)
        self.uv = np.dstack([u, v])
        # Contrast-normalised luma for motion estimation (immune to brightness flicker).
        hp = self.y - cv2.GaussianBlur(self.y, (0, 0), 6.0)
        sd = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 6.0)) + 2.0
        self.norm = np.clip(hp / sd * 40.0 + 128.0, 0, 255).astype(np.uint8)
        self.index = index


_dis_cache: dict = {}


def _dis():
    import threading
    key = threading.get_ident()
    d = _dis_cache.get(key)
    if d is None:
        d = _dis_cache[key] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return d


def _align(cur: _Low, ref: _Low):
    """Warp ref's Y/UV into cur's coordinates; returns (y, uv, weight)."""
    h, w = cur.y.shape
    flow = _dis().calc(cur.norm, ref.norm, None)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = xx + flow[..., 0], yy + flow[..., 1]
    y = cv2.remap(ref.y, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    uv = cv2.remap(ref.uv, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    nrm = cv2.remap(ref.norm.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    # Alignment quality on the normalised images (structure only, not brightness/colour).
    res = cv2.GaussianBlur(np.abs(nrm - cur.norm.astype(np.float32)), (0, 0), 2.0)
    wgt = np.clip(1.0 - (res - 12.0) / 20.0, 0.0, 1.0) * valid
    return y, uv, wgt.astype(np.float32)


def _box(a, r):
    return cv2.boxFilter(a, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def _fit(cur: _Low, ref_y, ref_uv, wgt, r: int):
    """Local weighted linear models ref ≈ A·cur + b (chroma 2x2, luma 1x1)."""
    W = _box(wgt, r) + 1e-4

    def m(x):
        return _box(x * wgt, r) / W

    u, v = cur.uv[..., 0] - 128.0, cur.uv[..., 1] - 128.0
    ru, rv = ref_uv[..., 0] - 128.0, ref_uv[..., 1] - 128.0
    mu, mv, mru, mrv = m(u), m(v), m(ru), m(rv)
    cuu = m(u * u) - mu * mu
    cuv = m(u * v) - mu * mv
    cvv = m(v * v) - mv * mv
    xuu = m(ru * u) - mru * mu
    xuv = m(ru * v) - mru * mv
    xvu = m(rv * u) - mrv * mu
    xvv = m(rv * v) - mrv * mv
    # Regularise toward A = I (eps in chroma units^2): weak colour structure -> mostly offset.
    eps = 6.0
    c00, c01, c11 = cuu + eps, cuv, cvv + eps
    det = c00 * c11 - c01 * c01
    i00, i01, i11 = c11 / det, -c01 / det, c00 / det
    x00, x01, x10, x11 = xuu + eps, xuv, xvu, xvv + eps
    a00 = x00 * i00 + x01 * i01
    a01 = x00 * i01 + x01 * i11
    a10 = x10 * i00 + x11 * i01
    a11 = x10 * i01 + x11 * i11
    # Keep the transform plausible (rotation/saturation change, no flips or blow-ups).
    for a in (a00, a11):
        np.clip(a, 0.3, 2.5, out=a)
    for a in (a01, a10):
        np.clip(a, -1.5, 1.5, out=a)
    bu = mru - (a00 * mu + a01 * mv)
    bv = mrv - (a10 * mu + a11 * mv)
    # Luma gain/offset.
    y, ry = cur.y, ref_y
    my_, mry = m(y), m(ry)
    cyy = m(y * y) - my_ * my_
    xyy = m(ry * y) - mry * my_
    epy = 10.0
    g = np.clip((xyy + epy) / (cyy + epy), 0.5, 2.0)
    by = mry - g * my_
    conf = np.clip(W * 1.5, 0.0, 1.0)
    return [a00, a01, a10, a11, bu, bv, g, by], conf


class Deflicker:
    """Streaming: push decoded planes in order, get corrected planes back (delay = radius)."""

    def __init__(self, info: VideoInfo, s: DeflickerSettings, keep: np.ndarray | None = None):
        self.info = info
        self.s = s
        self.keep = None
        if keep is not None:
            h = max(16, int(round(info.height * LOW_W / info.width)))
            self.keep = cv2.resize(keep.astype(np.float32), (LOW_W, h), interpolation=cv2.INTER_AREA) > 0.3
        self.r = max(1, int(s.radius))
        self.buf: deque = deque()   # (planes, _Low)
        self.n_in = 0
        self.n_out = 0

    def _correct(self, k: int) -> Planes:
        """Correct buffer item k using the others as reference."""
        planes, cur = self.buf[k]
        if self.s.strength <= 0:
            return planes
        refs = [lw for j, (_, lw) in enumerate(self.buf) if j != k and abs(lw.index - cur.index) <= self.r]
        if len(refs) < 2:
            return planes
        al = [_align(cur, ref) for ref in refs]
        ys = np.stack([a[0] for a in al])
        uvs = np.stack([a[1] for a in al])
        ws = np.stack([a[2] for a in al])
        # Weighted-median-like reference: median over the well-aligned neighbours.
        good = ws > 0.5
        ys_m = np.where(good, ys, np.nan)
        uv_m = np.where(good[..., None], uvs, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref_y = np.nanmedian(ys_m, axis=0)
                ref_uv = np.nanmedian(uv_m, axis=0)
        wgt = good.mean(axis=0).astype(np.float32)
        ref_y = np.where(np.isnan(ref_y), cur.y, ref_y).astype(np.float32)
        ref_uv = np.where(np.isnan(ref_uv), cur.uv, ref_uv).astype(np.float32)
        wgt = np.clip((wgt - 0.3) / 0.4, 0.0, 1.0)
        if self.keep is not None and self.keep.shape == wgt.shape:
            wgt = wgt * (~self.keep)   # OSD / prop guards: don't fit on them (correction still applies)

        r = max(3, int(round(self.s.window * LOW_W)))
        params, conf = _fit(cur, ref_y, ref_uv, wgt, r)
        params = [_box(p, r // 2) for p in params]

        # How much would the correction change this frame (at low res)?
        a00, a01, a10, a11, bu, bv, g, by = params
        u0, v0 = cur.uv[..., 0] - 128.0, cur.uv[..., 1] - 128.0
        du = a00 * u0 + a01 * v0 + bu - u0
        dv = a10 * u0 + a11 * v0 + bv - v0
        dc = cv2.GaussianBlur(np.hypot(du, dv), (0, 0), 3.0)
        dy = cv2.GaussianBlur(np.abs(g * cur.y + by - cur.y), (0, 0), 3.0)
        st = float(np.clip(self.s.strength, 0, 1))
        # Deadzone: estimation noise on clean frames must not cause shimmer.
        wc = np.clip((dc - 1.5) / 3.0, 0.0, 1.0) * conf * st
        wy = np.clip((dy - 1.5) / 3.0, 0.0, 1.0) * conf * st

        # Second pass for thin horizontal colour/brightness bands: after the region model,
        # whatever offset remains along a few scan lines (wide horizontally, thin vertically).
        uv1 = np.dstack([u0 + wc * du, v0 + wc * dv]) + 128.0
        y1 = cur.y + wy * (g * cur.y + by - cur.y)
        rh = max(16, LOW_W // 4)
        k = (2 * rh + 1, 3)
        Wb = cv2.boxFilter(wgt, -1, k) + 1e-4
        mb = lambda x: cv2.boxFilter(x * wgt, -1, k) / Wb
        ob_u = mb(ref_uv[..., 0] - uv1[..., 0])
        ob_v = mb(ref_uv[..., 1] - uv1[..., 1])
        ob_y = mb(ref_y - y1)
        # Only band-shaped residue: subtract what a much taller window sees (the region
        # model's leftover), keep what's specific to a few rows.
        kt = (2 * rh + 1, 15)
        Wt = cv2.boxFilter(wgt, -1, kt) + 1e-4
        mt = lambda x: cv2.boxFilter(x * wgt, -1, kt) / Wt
        ob_u = ob_u - mt(ref_uv[..., 0] - uv1[..., 0])
        ob_v = ob_v - mt(ref_uv[..., 1] - uv1[..., 1])
        ob_y = ob_y - mt(ref_y - y1)
        cb = np.clip(Wb * 1.5, 0.0, 1.0)
        wb_c = np.clip((np.hypot(ob_u, ob_v) - 2.0) / 3.0, 0.0, 1.0) * cb * st
        wb_y = np.clip((np.abs(ob_y) - 3.0) / 4.0, 0.0, 1.0) * cb * st
        ob_u, ob_v, ob_y = ob_u * wb_c, ob_v * wb_c, ob_y * wb_y

        info = self.info
        h, w = info.height, info.width
        cw, ch = info.chroma_size
        up_c = lambda p: cv2.resize(p, (cw, ch), interpolation=cv2.INTER_CUBIC)
        up_y = lambda p: cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC)
        sc = float(1 << (info.bits - 8))
        hi = (1 << info.bits) - 1
        U = planes.u.astype(np.float32) / sc - 128.0
        V = planes.v.astype(np.float32) / sc - 128.0
        A00, A01, A10, A11, BU, BV, WC = (up_c(p) for p in (a00, a01, a10, a11, bu, bv, wc))
        Un = A00 * U + A01 * V + BU
        Vn = A10 * U + A11 * V + BV
        U = U + WC * (Un - U) + up_c(ob_u)
        V = V + WC * (Vn - V) + up_c(ob_v)
        Y = planes.y.astype(np.float32) / sc
        G, BY, WY = up_y(g), up_y(by), up_y(wy)
        Y = Y + WY * (G * Y + BY - Y) + up_y(ob_y)
        q = lambda a: np.clip(np.rint(a * sc), 0, hi).astype(info.dtype)
        if max(float(wc.max()), float(wy.max()), float(wb_c.max()), float(wb_y.max())) < 0.02:
            return planes
        return Planes(q(Y), q(U + 128.0), q(V + 128.0))

    def push(self, planes: Planes) -> list[Planes]:
        self.buf.append((planes, _Low(planes, self.info, self.n_in)))
        self.n_in += 1
        out = []
        # Emit the frame that now has r frames after it.
        while self.n_out <= self.n_in - 1 - self.r:
            k = self.n_out - self.buf[0][1].index
            out.append(self._correct(k))
            self.n_out += 1
            while self.buf and self.buf[0][1].index < self.n_out - self.r:
                self.buf.popleft()
        return out

    def flush(self) -> list[Planes]:
        out = []
        while self.n_out < self.n_in:
            k = self.n_out - self.buf[0][1].index
            out.append(self._correct(k))
            self.n_out += 1
            while self.buf and self.buf[0][1].index < self.n_out - self.r:
                self.buf.popleft()
        return out
