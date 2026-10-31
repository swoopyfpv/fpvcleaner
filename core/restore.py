"""Restore engine (V3): reconstruct each frame from the nearest *good* frames.

Analog FPV (and badly broken digital) footage has damage that the current frame can't
be trusted for: whole-frame washouts, torn noise bands, coloured sparkle, constant
grain. So nothing here leans on the current frame's content for alignment:

1. Scan: every frame gets a temporal-consistency score against its neighbours (low res).
   Frames that disagree with all neighbours, or carry far more high-frequency noise than
   the frames around them, are "suspect" and are never used as references.
2. Estimate: for frame i, the nearest non-suspect frames P (before) and F (after) are
   motion-interpolated to i's moment. Screen-static content (OSD, prop guards) is taken
   from the unwarped P/F blend instead, chosen per pixel by which version P and F agree on.
3. Restore: suspect frames that are mostly broken are replaced by the estimate; partial
   damage (tears, sparkle) is replaced locally; everything else is denoised toward the
   estimate where it agrees with it (temporal grain reduction), plus optional chroma
   smoothing.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from .media import Planes, VideoInfo

SCAN_WIDTH = 240


@dataclass
class RestoreSettings:
    replace_frames: bool = True     # rebuild frames that are mostly broken (flashes, washouts)
    repair: bool = True             # rebuild locally damaged areas (tears, sparkle bands)
    sensitivity: float = 0.5        # how readily frames/areas count as damaged
    denoise: float = 0.4            # temporal grain reduction toward the estimate
    chroma_denoise: float = 0.3     # extra smoothing of colour noise
    max_gap: int = 6                # how far to look for a good frame on each side
    flow_quality: str = "balanced"  # fast | balanced | high | full
    protect_osd: bool = True        # keep screen-static overlay from P/F unwarped
    quality: str = "standard"       # standard | high (RIFE rebuild + FastDVDnet grain, needs PyTorch)
    deinterference: float = 0.8     # notch out periodic analog interference stripes
    deflicker: float = 0.8          # correct short colour/brightness flicker (hue shifts, bands)


FLOW = {
    "fast": (0.5, cv2.DISOPTICAL_FLOW_PRESET_FAST),
    "balanced": (0.75, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
    "high": (1.0, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
    "full": (1.0, cv2.DISOPTICAL_FLOW_PRESET_MEDIUM),
}
_tls = threading.local()


def _dis(preset: int):
    d = getattr(_tls, "d", None)
    if d is None:
        d = _tls.d = {}
    if preset not in d:
        d[preset] = cv2.DISOpticalFlow_create(preset)
    return d[preset]


_grids: dict = {}
_glock = threading.Lock()


def _grid(h, w):
    with _glock:
        g = _grids.get((h, w))
        if g is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            g = _grids[(h, w)] = (xx, yy)
            if len(_grids) > 8:
                _grids.pop(next(iter(_grids)))
        return g


def _flow_scale(info: VideoInfo, quality: str) -> float:
    # Keep the flow image around 480..960 px wide whatever the source size.
    target = {"fast": 480, "balanced": 720, "high": 960, "full": 99999}.get(quality, 720)
    return float(min(1.0, max(target / max(info.width, 1), 0.2)))


def _resize_flow(flow, w, h):
    fh, fw = flow.shape[:2]
    if (fw, fh) == (w, h):
        return flow
    out = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
    out[..., 0] *= w / fw
    out[..., 1] *= h / fh
    return out


# =================================================================== scan

def scan_image(y: np.ndarray, bits: int) -> np.ndarray:
    """Small 8-bit luma image used by the scan."""
    y8 = (y >> (bits - 8)).astype(np.uint8) if bits > 8 else y
    h, w = y8.shape
    sh = max(16, int(round(h * SCAN_WIDTH / w)))
    return cv2.resize(y8, (SCAN_WIDTH, sh), interpolation=cv2.INTER_AREA)


def _pair_residual(a: np.ndarray, b: np.ndarray) -> float:
    """Mean abs luma difference after aligning b to a (8-bit units, border cropped)."""
    f = _dis(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
    h, w = a.shape
    xx, yy = _grid(h, w)
    wb = cv2.remap(b.astype(np.float32), xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    m = max(4, w // 30)
    af = a.astype(np.float32)[m:-m, m:-m]
    bf = wb[m:-m, m:-m]
    # Exposure-normalised: auto-exposure pumping and glare are camera behaviour, not
    # transmission damage, and must not make a frame look broken.
    sa, sb = float(af.std()) + 1e-3, float(bf.std()) + 1e-3
    bn = (bf - float(bf.mean())) * (sa / sb) + float(af.mean())
    # A frame with its contrast collapsed (washout) stays clearly different.
    collapse = max(sa / sb, sb / sa)
    return float(np.mean(np.abs(bn - af))) * (1.0 if collapse < 1.8 else collapse / 1.8)


def sparkle_energy(planes: Planes, info: VideoInfo) -> float:
    """Analog sparkle level of a frame: short-range colour noise.

    Scene colour is smooth at chroma resolution; analog sparkle and colour noise are not.
    Measured as the median-filter residual of the chroma planes (robust to edges), so a
    detailed scene (roofs, foliage) doesn't count as noisy while it does with luma.
    """
    sc = float(1 << (info.bits - 8))
    tot = 0.0
    for p in (planes.u, planes.v):
        c = (p.astype(np.float32) / sc)
        if c.shape[1] > 400:
            c = cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA)
        c8 = np.clip(c, 0, 255).astype(np.uint8)
        tot += float(np.mean(np.abs(c - cv2.medianBlur(c8, 5).astype(np.float32))))
    return tot


def _noise_energy(a: np.ndarray) -> float:
    return float(np.mean(np.abs(cv2.Laplacian(a.astype(np.float32), cv2.CV_32F))))


class Scanner:
    """Streaming scan: feed small luma frames in order, then call classify()."""

    REACH = 2

    def __init__(self):
        self.res: dict[tuple[int, int], float] = {}
        self.noise: list[float] = []
        self.mean: list[float] = []
        self._window: list[tuple[int, np.ndarray]] = []

    def add(self, img: np.ndarray, sparkle: float | None = None):
        i = len(self.noise)
        self.noise.append(_noise_energy(img) if sparkle is None else sparkle)
        self.mean.append(float(img.mean()))
        for j, prev in self._window:
            self.res[(j, i)] = _pair_residual(prev, img)
        self._window.append((i, img))
        if len(self._window) > self.REACH:
            self._window.pop(0)

    def classify(self, sensitivity: float = 0.5) -> "ScanResult":
        return classify(len(self.noise), self.res, self.noise, self.mean, sensitivity)


@dataclass
class ScanResult:
    score: np.ndarray        # temporal inconsistency relative to local norm (1 = normal)
    noise: np.ndarray        # high-frequency energy relative to local norm
    suspect: np.ndarray      # bool: never use as a reference, candidate for repair
    severe: np.ndarray       # bool: very likely an unusable frame (flash/washout)
    extra: dict = field(default_factory=dict)

    def nearest_good(self, i: int, direction: int, max_gap: int) -> int | None:
        """Nearest clean frame in that direction; inside a long damaged stretch (no clean
        frame in reach) the least damaged non-broken frame nearby instead."""
        n = len(self.suspect)
        for k in range(1, max_gap + 1):
            j = i + direction * k
            if j < 0 or j >= n:
                break
            if not self.suspect[j]:
                return j
        # Fallback: best of the next few frames (not broken, lowest badness).
        best, best_b = None, None
        for k in range(1, min(max_gap, 3) + 1):
            j = i + direction * k
            if j < 0 or j >= n:
                continue
            b = float(max(self.score[j], self.noise[j])) * (1.5 if self.severe[j] else 1.0)
            if best_b is None or b < best_b:
                best, best_b = j, b
        if best is not None and self.suspect[i]:
            here = float(max(self.score[i], self.noise[i]))
            if best_b < 0.8 * here:          # only if clearly better than this frame
                return best
        return None


def _local_median(x: np.ndarray, radius: int = 8, mask: np.ndarray | None = None) -> np.ndarray:
    out = np.empty_like(x)
    for i in range(len(x)):
        lo, hi = max(0, i - radius), min(len(x), i + radius + 1)
        seg = x[lo:hi]
        if mask is not None:
            keep = seg[~mask[lo:hi]]
            seg = keep if len(keep) >= 3 else seg
        out[i] = np.median(seg)
    return out


def _baseline(x: np.ndarray, mask: np.ndarray, radius: int = 25, q: float = 50.0) -> np.ndarray:
    """Robust 'normal' level per frame: a low percentile of the non-suspect frames around it,
    capped by the clip-wide level, so a long damaged stretch can't become the norm."""
    n = len(x)
    good = x[~mask] if (~mask).sum() >= 5 else x
    glob = float(np.percentile(good, q))
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - radius), min(n, i + radius + 1)
        seg = x[lo:hi][~mask[lo:hi]]
        if len(seg) < 5:
            seg = x[lo:hi]
        out[i] = min(float(np.percentile(seg, q)), 1.4 * glob)
    return out


def classify(n: int, res: dict, noise: Sequence[float], mean: Sequence[float], sensitivity: float = 0.5) -> ScanResult:
    if n == 0:
        z = np.zeros(0)
        return ScanResult(z, z, z.astype(bool), z.astype(bool))
    noise = np.asarray(noise, np.float64)
    mean = np.asarray(mean, np.float64)
    sens = float(np.clip(sensitivity, 0, 1))
    t_score = 2.9 - 1.0 * sens       # 0.5 -> 2.4x the normal level
    t_noise = 2.2 - 0.4 * sens       # 0.5 -> 2.0x
    suspect = np.zeros(n, bool)
    b = np.zeros(n)
    score = nrel = np.ones(n)
    for _ in range(4):  # re-score without suspect neighbours (a good frame next to a flash isn't bad)
        for i in range(n):
            rs = []
            for j in range(i - Scanner.REACH, i + Scanner.REACH + 1):
                if j == i or j < 0 or j >= n:
                    continue
                v = res.get((min(i, j), max(i, j)))
                if v is not None:
                    rs.append((suspect[j], v))
            good = sorted(v for s, v in rs if not s)
            allv = sorted(v for _, v in rs)
            if len(good) >= 2:
                b[i] = good[1]
            elif len(good) == 1:
                b[i] = good[0]
            elif allv:
                b[i] = allv[min(1, len(allv) - 1)]
        score = b / np.maximum(_baseline(b, suspect), 1.0)
        nrel = noise / np.maximum(_baseline(noise, suspect), 0.05)
        new = (score > t_score) | (nrel > t_noise) | ((nrel > 0.75 * t_noise) & (score > 1.6))
        if np.array_equal(new, suspect):
            break
        suspect = new
    mbase = _local_median(mean, 8, suspect)
    severe = suspect & ((score > 2.0 * t_score) | (np.abs(mean - mbase) > 25) | (nrel > 2.0 * t_noise))
    return ScanResult(score, nrel, suspect, severe)


# =================================================================== clip-wide static layer

class StaticPrior:
    """Screen-static layer (OSD, prop guards, lens dirt) learned from frames across the clip.

    Collect luma of sampled frames; after the scan, the per-pixel temporal spread over the
    *good* samples says what never moves on screen while the camera flies around.
    """

    def __init__(self, max_samples: int = 40):
        self.max_samples = max_samples
        self.samples: list[tuple[int, np.ndarray]] = []
        self.template: np.ndarray | None = None

    def offer(self, index: int, y8_half: np.ndarray, stride: int):
        if index % max(1, stride) == 0 and len(self.samples) < self.max_samples * 2:
            self.samples.append((index, y8_half))

    def build(self, suspect: np.ndarray, full_size: tuple[int, int]) -> np.ndarray | None:
        good = [img for i, img in self.samples if i < len(suspect) and not suspect[i]]
        if len(good) < 8:
            return None
        if len(good) > self.max_samples:
            good = good[:: int(np.ceil(len(good) / self.max_samples))]
        st = np.stack(good)
        p10, p50, p90 = (np.percentile(st, q, axis=0).astype(np.float32) for q in (10, 50, 90))
        self.template = cv2.resize(p50, full_size, interpolation=cv2.INTER_LINEAR)
        spread = p90 - p10
        if np.median(spread) < 20:
            return None  # camera barely moved: no evidence what is screen-static
        stable = np.clip((22.0 - spread) / 10.0, 0.0, 1.0)
        # OSD glyphs: bright in nearly every frame, edged by dark outlines.
        edge = np.abs(cv2.Laplacian(p50, cv2.CV_32F, ksize=3))
        glyph = ((p10 > 175.0) & (edge > 25.0)).astype(np.float32)
        glyph = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        raw = (np.maximum(stable, glyph) > 0.5).astype(np.uint8)
        # Solid regions over whole text lines / guards: a patchy map would mix warped and
        # copied pixels inside one glyph and ghost it.
        sc = max(1, raw.shape[1] // 720)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17 * sc, 7 * sc)))
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        keep = np.zeros(n, np.uint8)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 40 * sc * sc
        raw = keep[lab]
        raw = cv2.dilate(raw, np.ones((7 * sc, 9 * sc), np.uint8))
        prior = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.5)
        return cv2.resize(prior, full_size, interpolation=cv2.INTER_LINEAR)


def sample_luma(y: np.ndarray, bits: int) -> np.ndarray:
    """8-bit luma for the static-layer sample: full size up to 1080p, halved above."""
    y8 = (y >> (bits - 8)).astype(np.uint8) if bits > 8 else y
    if y8.shape[1] > 1920:
        y8 = cv2.resize(y8, (y8.shape[1] // 2, y8.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return y8


def half_luma(y: np.ndarray, bits: int) -> np.ndarray:
    y8 = (y >> (bits - 8)).astype(np.uint8) if bits > 8 else y
    return cv2.resize(y8, (max(16, y8.shape[1] // 2), max(16, y8.shape[0] // 2)), interpolation=cv2.INTER_AREA)


# =================================================================== periodic interference

def _spectrum(y: np.ndarray) -> np.ndarray:
    hp = y - cv2.GaussianBlur(y, (0, 0), 6)
    h, w = y.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    return np.log1p(np.abs(np.fft.fft2(hp * win)))


def _peak_map(y: np.ndarray) -> np.ndarray:
    """Shifted log spectrum minus its local background: narrow peaks stand out."""
    L = np.fft.fftshift(_spectrum(y))
    return L - cv2.GaussianBlur(L, (0, 0), 5)


def stripe_frequency(ys: Sequence[np.ndarray]) -> int | None:
    """Horizontal frequency (cycles per frame width) of analog interference stripes, if any.

    The beat pattern keeps its horizontal frequency while its angle drifts frame to frame,
    so strong off-axis peaks from many frames pile up in one column of the spectrum.
    """
    votes: dict[int, float] = {}
    hits: dict[int, int] = {}
    for y in ys:
        pk = _peak_map(y.astype(np.float32))
        h, w = pk.shape
        cy, cx = h // 2, w // 2
        pk[:, :cx + 3] = 0          # one half-plane is enough (symmetry), skip vertical axis
        pk[cy - 2:cy + 3, :] = 0    # skip horizontal axis
        pk[:, cx + w // 2 - 4:] = 0  # skip Nyquist edge
        k = int(np.argmax(pk))
        py, px = divmod(k, w)
        if pk[py, px] > 1.5:
            votes[px - cx] = votes.get(px - cx, 0.0) + float(pk[py, px])
            hits[px - cx] = hits.get(px - cx, 0) + 1
    if not votes:
        return None
    fx, v = max(votes.items(), key=lambda kv: kv[1])
    near = sum(votes.get(fx + d, 0.0) for d in (-1, 0, 1))
    n_hit = sum(hits.get(fx + d, 0) for d in (-1, 0, 1))
    # Real interference is the same pattern in most frames; scene texture (roof tiles,
    # fences) only lines up now and then. Also: interference is fine (period < 1/12 width).
    consistent = n_hit >= max(4, 0.4 * len(ys)) and near > 0.5 * sum(votes.values())
    return int(fx) if consistent and near > 10.0 and fx >= 12 else None


def interference_notch(y: np.ndarray, fx0: int, strength: float) -> np.ndarray | None:
    """Notch mask (unshifted FFT layout, multiply) for the stripe peaks in this frame."""
    if strength <= 0:
        return None
    pk = _peak_map(y)
    h, w = pk.shape
    cy, cx = h // 2, w // 2
    cols = [cx + fx0 + d for d in (-2, -1, 0, 1, 2) if 0 <= cx + fx0 + d < w]
    sub = pk[:, cols]
    sub[cy - 2:cy + 3, :] = 0
    found = []
    for _ in range(3):  # up to three stripe components (main + drift/harmonic)
        k = int(np.argmax(sub))
        r, c = divmod(k, sub.shape[1])
        if sub[r, c] < 1.0:
            break
        found.append((r, cols[c]))
        sub[max(0, r - 3):r + 4, :] = 0
    if not found:
        return None
    yy, xx = np.mgrid[0:h, 0:w]
    notch = np.ones((h, w), np.float32)
    st = float(np.clip(strength, 0, 1))
    for py, px in found:
        for qy, qx in ((py, px), (2 * cy - py, 2 * cx - px)):
            g = np.exp(-(((yy - qy) ** 2) / (2 * 3.0 ** 2) + ((xx - qx) ** 2) / (2 * 1.8 ** 2))).astype(np.float32)
            notch *= 1.0 - st * g
    return np.fft.ifftshift(notch)


def apply_notch(img: np.ndarray, notch: np.ndarray) -> np.ndarray:
    m = float(img.mean())
    return (np.real(np.fft.ifft2(np.fft.fft2(img - m) * notch)) + m).astype(np.float32)


# =================================================================== clip model

class ClipModel:
    """Everything learned from a pass over the clip: frame quality, static layer, stripes."""

    def __init__(self, n_frames_hint: int = 0):
        self.scanner = Scanner()
        self.prior_src = StaticPrior()
        self.stripe_src: list[np.ndarray] = []
        self.stride = max(1, n_frames_hint // 60) if n_frames_hint else 3
        self.scan: ScanResult | None = None
        self.prior: np.ndarray | None = None
        self.template: np.ndarray | None = None
        self.stripes: int | None = None
        self.size: tuple[int, int] | None = None

    def add(self, planes: Planes, info: VideoInfo):
        i = len(self.scanner.noise)
        self.size = (info.width, info.height)
        self.scanner.add(scan_image(planes.y, info.bits), sparkle_energy(planes, info))
        if i % self.stride == 0:
            self.prior_src.offer(i, sample_luma(planes.y, info.bits), 1)
            if len(self.stripe_src) < 40:
                self.stripe_src.append(half_luma(planes.y, info.bits))

    def finish(self, sensitivity: float = 0.5) -> "ClipModel":
        self.scan = self.scanner.classify(sensitivity)
        if self.size:
            self.prior = self.prior_src.build(self.scan.suspect, self.size)
            self.template = self.prior_src.template if self.prior is not None else None
        self.stripes = stripe_frequency(self.stripe_src) if len(self.stripe_src) >= 4 else None
        return self

    @property
    def osd_ref(self):
        return None if self.prior is None or self.template is None else (self.template, self.prior)

    def reclassify(self, sensitivity: float):
        self.scan = self.scanner.classify(sensitivity)

    @property
    def n(self) -> int:
        return len(self.scanner.noise)

    def summary(self) -> dict:
        sc = self.scan
        if sc is None:
            return {}
        return {
            "frames": int(len(sc.suspect)),
            "suspect": [int(i) for i in np.flatnonzero(sc.suspect)],
            "severe": [int(i) for i in np.flatnonzero(sc.severe)],
            "score": [round(float(x), 2) for x in sc.score],
            "noise": [round(float(x), 2) for x in sc.noise],
            "stripes": self.stripes,
            "static_layer": bool(self.prior is not None),
        }


# =================================================================== frames

class RFrame:
    """Float views of a frame in 8-bit units, computed lazily and cached."""

    __slots__ = ("planes", "info", "index", "scale", "_y", "_uv", "_g", "stripes", "deint", "had_stripes")

    def __init__(self, planes: Planes, info: VideoInfo, index: int, stripes: int | None = None, deint: float = 0.0):
        self.planes, self.info, self.index = planes, info, index
        self.scale = float(1 << (info.bits - 8))
        self._y = self._uv = None
        self._g: dict = {}
        self.stripes, self.deint, self.had_stripes = stripes, deint, False

    @property
    def y(self) -> np.ndarray:
        """Luma in 8-bit units, with interference stripes notched out when configured."""
        if self._y is None:
            y = self.planes.y.astype(np.float32) / self.scale
            if self.stripes and self.deint > 0:
                notch = interference_notch(y, self.stripes, self.deint)
                if notch is not None:
                    y = apply_notch(y, notch)
                    self.had_stripes = True
            self._y = y
        return self._y

    @property
    def uv(self) -> np.ndarray:
        if self._uv is None:
            self._uv = np.dstack([self.planes.u.astype(np.float32) / self.scale,
                                  self.planes.v.astype(np.float32) / self.scale])
        return self._uv

    def gray(self, scale: float) -> np.ndarray:
        g = self._g.get(scale)
        if g is None:
            y8 = (self.planes.y >> (self.info.bits - 8)).astype(np.uint8) if self.info.bits > 8 else self.planes.y
            if scale < 0.999:
                y8 = cv2.resize(y8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            g = self._g[scale] = np.ascontiguousarray(y8)
        return g

    def warm(self, quality: str):
        _ = self.y, self.uv
        self.gray(_flow_scale(self.info, quality))


@dataclass
class Estimate:
    y: np.ndarray        # (h, w)
    uv: np.ndarray       # (ch, cw, 2)
    conf: np.ndarray     # (h, w) 0..1: how much P and F agree on this estimate
    static: np.ndarray   # (h, w) 0..1: taken from the screen-static (unwarped) blend
    two_sided: bool
    y_p: np.ndarray | None = None   # previous good frame, warped to this moment (luma)
    y_f: np.ndarray | None = None   # next good frame, warped to this moment (luma)
    uv_p: np.ndarray | None = None  # previous good frame, warped (chroma)
    uv_f: np.ndarray | None = None  # next good frame, warped (chroma)
    y_sharp: np.ndarray | None = None  # blend's brightness + one neighbour's detail (no softening)

    @property
    def fill_y(self) -> np.ndarray:
        """Luma to fill damaged areas with: as sharp as a real frame."""
        return self.y_sharp if self.y_sharp is not None else self.y


def _blur(x, s=1.5):
    return cv2.GaussianBlur(x, (0, 0), s)


def build_estimate(P: RFrame | None, F: RFrame | None, t: float, s: RestoreSettings,
                   prior: np.ndarray | None = None) -> Estimate | None:
    """Motion-interpolated estimate of the frame at fraction t between P (t=0) and F (t=1)."""
    if P is None and F is None:
        return None
    ref = P if P is not None else F
    info = ref.info
    h, w = info.height, info.width
    cw, ch = info.chroma_size
    if P is None or F is None:
        # One-sided: hold the nearest good frame. Low confidence, only used for washouts.
        return Estimate(ref.y, ref.uv, np.full((h, w), 0.5, np.float32), np.zeros((h, w), np.float32), False)

    fs = _flow_scale(info, s.flow_quality)
    dis = _dis(FLOW.get(s.flow_quality, FLOW["balanced"])[1])
    gp, gf = P.gray(fs), F.gray(fs)
    f01 = dis.calc(gp, gf, None)
    f10 = dis.calc(gf, gp, None)
    # Super-SloMo style approximation of the flows from time t back to P and forward to F.
    ft0 = -(1 - t) * t * f01 + t * t * f10
    ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10

    xx, yy = _grid(h, w)
    a0, a1 = _resize_flow(ft0, w, h), _resize_flow(ft1, w, h)
    wp = cv2.remap(P.y, xx + a0[..., 0], yy + a0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wf = cv2.remap(F.y, xx + a1[..., 0], yy + a1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cx, cy = _grid(ch, cw)
    c0, c1 = _resize_flow(ft0, cw, ch), _resize_flow(ft1, cw, ch)
    wpu = cv2.remap(P.uv, cx + c0[..., 0], cy + c0[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wfu = cv2.remap(F.uv, cx + c1[..., 0], cy + c1[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Per pixel: do P and F agree better after warping (scene) or unwarped (screen-static)?
    d_warp = _blur(np.abs(wp - wf), 2.0)
    d_stat = _blur(np.abs(P.y - F.y), 2.0)
    static = np.clip(0.5 + (d_warp - d_stat) / 6.0, 0.0, 1.0) * np.clip(1.0 - (d_stat - 4.0) / 8.0, 0.0, 1.0)
    static = np.clip((static - 0.3) / 0.4, 0.0, 1.0)  # decide: half-and-half would ghost
    # Flat areas (sky, fog, walls) look "static" by this test whenever the camera moves
    # slowly; only areas with structure can be told apart. Keep the learned layer (prior).
    struct = cv2.boxFilter(np.abs(_hf(P.y)) + np.abs(_hf(F.y)), -1, (9, 9))
    static = static * np.clip((struct - 3.0) / 4.0, 0.0, 1.0)
    if prior is not None and prior.shape == static.shape:
        static = np.maximum(static, prior)
    if not s.protect_osd:
        static = np.zeros_like(static)
    static = _blur(static, 1.0)

    # Where the warped pair disagrees (occlusion), lean on the temporally closer frame.
    wt = np.full((h, w), t, np.float32)
    lean = np.clip((d_warp - 8.0) / 16.0, 0.0, 1.0)
    wt = wt * (1 - lean) + (1.0 if t > 0.5 else 0.0) * lean
    y_mo = wp * (1 - wt) + wf * wt
    # Screen-static layer from the nearer neighbour, not a blend: analog sync jitter
    # shifts the OSD by a few pixels between frames, and blending would ghost it.
    near = P if t <= 0.5 else F
    y_st = near.y
    y = y_mo * (1 - static) + y_st * static

    wtc = cv2.resize(wt, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
    stc = cv2.resize(static, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
    uv_mo = wpu * (1 - wtc) + wfu * wtc
    uv_st = near.uv
    uv = uv_mo * (1 - stc) + uv_st * stc

    dis_best = d_warp * (1 - static) + d_stat * static
    conf = np.clip(1.0 - (dis_best - 5.0) / 12.0, 0.0, 1.0)
    # Averaging two neighbours that don't line up perfectly (fast motion) softens detail.
    # For filling, keep the blend's low frequencies but take the detail from ONE neighbour:
    # the one the blend leans to (temporally nearer, or the visible one in occlusions).
    side = np.clip((wt - 0.5) * 8.0 + 0.5, 0.0, 1.0)
    lp = lambda a: cv2.GaussianBlur(a, (0, 0), 2.0)
    detail = (wp - lp(wp)) * (1 - side) + (wf - lp(wf)) * side
    y_sharp = lp(y) + detail
    y_sharp = y_sharp * (1 - static) + y * static
    return Estimate(y, uv, conf, static, True, wp, wf, wpu, wfu, y_sharp)


@dataclass
class RestoreResult:
    planes: Planes
    action: str                 # "replaced" | "repaired" | "denoised" | "kept"
    damaged_fraction: float
    debug: dict | None = None


def _to_int(arr, scale, bits, dtype):
    return np.clip(np.rint(arr * scale), 0, (1 << bits) - 1).astype(dtype)





def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs as inclusive (start, end) row ranges."""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def _local_ncc(a: np.ndarray, b: np.ndarray, win: int = 15) -> np.ndarray:
    """Local normalized cross-correlation (structure agreement), -1..1."""
    k = (win, win)
    ma, mb = cv2.boxFilter(a, -1, k), cv2.boxFilter(b, -1, k)
    va = cv2.boxFilter(a * a, -1, k) - ma * ma
    vb = cv2.boxFilter(b * b, -1, k) - mb * mb
    cov = cv2.boxFilter(a * b, -1, k) - ma * mb
    return cov / np.sqrt(np.maximum(va, 1.0) * np.maximum(vb, 1.0))


def _hf(img: np.ndarray) -> np.ndarray:
    """Horizontal high-frequency magnitude (per pixel)."""
    d = np.zeros_like(img)
    d[:, 1:] = np.abs(np.diff(img, axis=1))
    return d


def _vertical_fill(arr: np.ndarray, a: int, b: int, bad: np.ndarray | None = None,
                   blur: float = 1.5) -> np.ndarray | None:
    """Rows a..b rebuilt by interpolating between clean rows above and below.

    Boundary rows are taken a little outside the band (skipping rows flagged as damaged)
    and smoothed horizontally, so leftover noise in them doesn't turn into vertical streaks.
    """
    h = arr.shape[0]

    def pick(rows):
        rows = [r for r in rows if 0 <= r < h and (bad is None or not bad[r])]
        if not rows:
            return None
        v = arr[rows].mean(axis=0)
        if blur > 0:
            v = cv2.GaussianBlur(v[None], (0, 0), sigmaX=blur, sigmaY=0.1)[0]
        return v

    top = pick(range(a - 4, a))
    bot = pick(range(b + 1, b + 5))
    n = b - a + 1
    if top is None and bot is None:
        return None
    if top is None:
        return np.repeat(bot[None], n, axis=0)
    if bot is None:
        return np.repeat(top[None], n, axis=0)
    t = ((np.arange(n, dtype=np.float32) + 1.0) / (n + 1.0)).reshape((n,) + (1,) * (arr.ndim - 1))
    return top[None] * (1 - t) + bot[None] * t


def _vertical_anomaly(img: np.ndarray, near: int, far: int) -> np.ndarray:
    """How much each pixel differs from BOTH the rows above and the rows below.

    Thin horizontal lines light up; ordinary horizontal edges don't (they match one side).
    """
    h = img.shape[0]
    pad = np.pad(img, ((far, far),) + ((0, 0),) * (img.ndim - 1), mode="edge")
    above = np.mean([pad[far - k: far - k + h] for k in range(near, far + 1)], axis=0)
    below = np.mean([pad[far + k: far + k + h] for k in range(near, far + 1)], axis=0)
    if img.ndim == 3:
        da = np.sqrt(((img - above) ** 2).sum(-1))
        db = np.sqrt(((img - below) ** 2).sum(-1))
    else:
        da, db = np.abs(img - above), np.abs(img - below)
    return np.minimum(da, db)


def osd_presence(y: np.ndarray, osd_ref) -> float | None:
    """Correlation of the frame's static layer with the clip's OSD template (1 = intact)."""
    if osd_ref is None:
        return None
    tpl, mask = osd_ref
    m = mask > 0.5
    if m.sum() < 200 or tpl.shape != y.shape:
        return None
    a = y[m] - y[m].mean()
    b = tpl[m] - tpl[m].mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-6
    return float((a * b).sum() / den)


def _remove_impulses(y: np.ndarray, uv: np.ndarray, strength: float, keep: np.ndarray | None = None):
    """Analog sparkle (single bright/dark/coloured pixels and short dashes) removed in place.

    Only pixels that clearly stick out of their own neighbourhood are replaced by the local
    median; everything else stays untouched, so the frame keeps its sharpness. Needs no
    other frames, so it also works inside long dropouts.
    """
    h, w = y.shape
    y8 = np.clip(y, 0, 255).astype(np.uint8)
    med_y = cv2.medianBlur(y8, 5).astype(np.float32)
    dev_y = np.abs(y - med_y)
    # Local texture measured on the median image (sparkle removed there), so dense sparkle
    # can't raise its own threshold; real texture (tiles, foliage) still tolerates more.
    m8 = np.clip(med_y, 0, 255).astype(np.uint8)
    spread = cv2.boxFilter(np.abs(med_y - cv2.medianBlur(m8, 7).astype(np.float32)), -1, (7, 7))
    k = 3.5 - 1.5 * strength
    imp_y = dev_y > np.maximum(14.0, k * (spread + 2.0))
    ch, cw = uv.shape[:2]
    med_c = np.dstack([cv2.medianBlur(np.clip(uv[..., i], 0, 255).astype(np.uint8), 5).astype(np.float32) for i in range(2)])
    dev_c = np.hypot(uv[..., 0] - med_c[..., 0], uv[..., 1] - med_c[..., 1])
    mc8 = [np.clip(med_c[..., i], 0, 255).astype(np.uint8) for i in range(2)]
    spread_c = cv2.boxFilter(sum(np.abs(med_c[..., i] - cv2.medianBlur(mc8[i], 7).astype(np.float32)) for i in range(2)),
                             -1, (7, 7))
    imp_c = dev_c > np.maximum(9.0, k * (spread_c + 1.5))
    # Coloured sparkle on the luma grid too.
    imp_y |= cv2.resize(imp_c.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool) & (dev_y > 8.0)
    if keep is not None:
        imp_y &= ~keep
        imp_c &= ~cv2.resize(keep.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)
    imp_y = cv2.dilate(imp_y.astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
    imp_c = cv2.dilate(imp_c.astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
    oy = np.where(imp_y, med_y, y)
    ouv = np.where(imp_c[..., None], med_c, uv)
    # Dense sparkle: a second, larger-window pass where many impulses cluster.
    dens = cv2.boxFilter(imp_y.astype(np.float32), -1, (9, 9))
    dense = dens > 0.25
    if dense.any():
        my2 = cv2.medianBlur(np.clip(oy, 0, 255).astype(np.uint8), 7).astype(np.float32)
        d2 = np.abs(oy - my2)
        imp2 = dense & (d2 > np.maximum(10.0, 2.5 * (spread + 2.0)))
        oy = np.where(imp2, my2, oy)
        dc = cv2.resize(dense.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)
        mc2 = np.dstack([cv2.medianBlur(np.clip(ouv[..., i], 0, 255).astype(np.uint8), 5).astype(np.float32) for i in range(2)])
        ouv = np.where(dc[..., None], mc2, ouv)
        imp_y = imp_y | imp2
    return oy, ouv, imp_y


def _tone_transfer(y: np.ndarray, uv: np.ndarray, est: "Estimate", exclude: np.ndarray | None,
                   grid: tuple[int, int] = (8, 6)):
    """Region-wise levels correction of a washed-out frame toward the neighbour estimate.

    The frame keeps its own picture (and timing); only brightness, contrast and colour
    cast are matched per region. Where detail is truly blown out, the estimate is blended
    in. Returns corrected y, uv and the weight map of estimate content used.
    """
    h, w = y.shape
    gx, gy = grid
    a_map = np.ones((gy, gx), np.float32)
    b_map = np.zeros((gy, gx), np.float32)
    loss = np.zeros((gy, gx), np.float32)
    cbias = np.zeros((gy, gx, 2), np.float32)
    ch, cw = uv.shape[:2]
    euv = est.uv
    valid = est.conf > 0.4
    if exclude is not None:
        valid &= ~exclude
    for j in range(gy):
        for i in range(gx):
            ys, ye = j * h // gy, (j + 1) * h // gy
            xs, xe = i * w // gx, (i + 1) * w // gx
            v = valid[ys:ye, xs:xe]
            if v.mean() < 0.2:
                continue
            c = y[ys:ye, xs:xe][v]
            e = est.y[ys:ye, xs:xe][v]
            sc_, se = float(c.std()) + 0.5, float(e.std()) + 0.5
            a = float(np.clip(se / sc_, 0.6, 3.0))
            if abs(float(e.mean()) - float(c.mean())) < 4.0 and abs(a - 1.0) < 0.15:
                continue  # region is fine: leave it exactly as it is
            a_map[j, i] = a
            b_map[j, i] = float(e.mean()) - a * float(c.mean())
            # Detail that a gain can't bring back (blown to white, flat).
            loss[j, i] = float(np.clip(1.0 - (sc_ * a) / (0.8 * se), 0.0, 1.0)) if se > 6.0 else 0.0
            cys, cye = j * ch // gy, (j + 1) * ch // gy
            cxs, cxe = i * cw // gx, (i + 1) * cw // gx
            cbias[j, i] = (euv[cys:cye, cxs:cxe] - uv[cys:cye, cxs:cxe]).reshape(-1, 2).mean(axis=0)
    up = lambda m, W, H: cv2.GaussianBlur(cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 6)
    A, B, L = up(a_map, w, h), up(b_map, w, h), np.clip(up(loss, w, h), 0, 1)
    yc = A * y + B
    yc = yc * (1 - L) + est.fill_y * L
    CB = up(cbias, cw, ch)
    uvc = uv + CB
    Lc = cv2.resize(L, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
    uvc = uvc * (1 - Lc) + euv * Lc
    return yc, uvc, L


def _row_lift_two(y: np.ndarray, est: "Estimate", valid: np.ndarray, sens: float) -> np.ndarray | None:
    """Lift that the frame has relative to BOTH neighbours (a lift in a neighbour must not
    make this frame look dimmed). Falls back to the blended estimate if sides are missing."""
    if est.y_p is None or est.y_f is None:
        return _row_lift(y, est.y, valid, sens)
    cp = _row_lift(y, est.y_p, valid, sens)
    cf = _row_lift(y, est.y_f, valid, sens)
    if cp is None or cf is None:
        return None
    same = np.sign(cp) == np.sign(cf)
    corr = np.where(same, np.sign(cp) * np.minimum(np.abs(cp), np.abs(cf)), 0.0).astype(np.float32)
    corr = cv2.GaussianBlur(corr[:, None], (1, 0), sigmaX=0.1, sigmaY=2.0)[:, 0]
    return corr if np.abs(corr).max() > 1.0 else None


def _row_lift(y: np.ndarray, ref: np.ndarray, valid: np.ndarray, sens: float) -> np.ndarray | None:
    """Per-row brightness offset of a localized analog lift band (h,), or None.

    Analog interference often lifts (or dims) a stretch of scan lines across the full
    width. Measured as the per-row median difference to the neighbour estimate; a global
    exposure change (all rows) is left alone, only a localized bump is corrected.
    """
    h, w = y.shape
    d = y - ref
    # Rows whose detail is gone (blown white, noise) are lost, not lifted: never "correct"
    # them back to grey, the band repair rebuilds them instead.
    hy = _hf(y).mean(axis=1)
    hr = _hf(ref).mean(axis=1) + 0.5
    keep_row = hy > 0.5 * hr          # noisy rows still carry a usable brightness median
    rd = np.full(h, np.nan, np.float32)
    for r in range(h):
        v = valid[r]
        if keep_row[r] and v.sum() > 0.2 * w:
            rd[r] = np.median(d[r][v])
    ok = ~np.isnan(rd)
    if ok.sum() < h * 0.5:
        return None
    rd = np.interp(np.arange(h), np.flatnonzero(ok), rd[ok]).astype(np.float32)
    rd = cv2.GaussianBlur(rd[:, None], (1, 0), sigmaX=0.1, sigmaY=2.0)[:, 0]
    base = float(np.median(rd))
    bump = rd - base
    noise = float(np.median(np.abs(np.diff(rd)))) * 3.0 + 1.0
    thr = max(8.0 - 3.0 * sens, 2.5 * noise)   # real analog lifts are 10-25 levels
    sig = np.abs(bump) > thr
    if not sig.any():
        return None
    corr = np.zeros(h, np.float32)
    tallest = 0
    for a, b in _runs(sig):
        if b - a + 1 < 4 or b - a + 1 > 0.6 * h:
            continue
        tallest = max(tallest, b - a + 1)
        # Extend to where the bump fades out, so no edge is left behind.
        while a > 0 and abs(bump[a - 1]) > 1.0 and np.sign(bump[a - 1]) == np.sign(bump[a]):
            a -= 1
        while b < h - 1 and abs(bump[b + 1]) > 1.0 and np.sign(bump[b + 1]) == np.sign(bump[b]):
            b += 1
        corr[a:b + 1] = bump[a:b + 1]
    # Lost rows (no detail) aren't corrected; taper into them instead of a hard zero,
    # which would create a notch line at the boundary.
    if (~keep_row).any() and keep_row.any():
        k = keep_row.astype(np.float32)
        kb = cv2.GaussianBlur(k[:, None], (1, 0), sigmaX=0.1, sigmaY=2.0)[:, 0]
        corr = corr * np.clip(kb, 0, 1)
    corr = np.clip(corr, -35.0, 35.0)
    # A lift is smooth along the rows; never let the correction itself create row edges.
    # Tall lifts (large washed areas) are measured noisily row by row: smooth them more.
    sg = float(np.clip(tallest / 6.0, 3.0, 12.0))
    corr = cv2.GaussianBlur(corr[:, None], (1, 0), sigmaX=0.1, sigmaY=sg)[:, 0]
    return corr if np.abs(corr).max() > 0 else None


def restore_frame(cur: RFrame, P: RFrame | None, F: RFrame | None, suspect: bool, severe: bool,
                  s: RestoreSettings, prior: np.ndarray | None = None, debug: bool = False,
                  osd_ref=None, refine=None, refs_clean: bool = True) -> RestoreResult:
    """Keep the frame wherever it is intact; rebuild only what is broken.

    Analog damage runs along scan lines, so damage is found per row band:
    - thin bands (colour lines, sparkle rows) are filled from the clean rows directly above
      and below in the same frame: no motion artefacts, no time shift;
    - thick bands (e.g. a washed-out lower third) are taken from the neighbour frames,
      brightness-matched to the intact rows and blended in softly;
    - the whole frame is only replaced on real signal loss: nearly all rows broken and the
      OSD gone with them (camera glare keeps the OSD, transmission loss wipes it).
    """
    info = cur.info
    h, w = info.height, info.width
    cw, ch = info.chroma_size
    t = 0.5
    if P is not None and F is not None:
        t = (cur.index - P.index) / max(F.index - P.index, 1)
    est = build_estimate(P, F, t, s, prior)
    two = est is not None and est.two_sided
    y, uv = cur.y, cur.uv
    # Where the interpolated neighbours don't even match this frame's structure (very fast
    # motion), they must not decide anything: the frame's own picture wins there.
    trust = None
    if two:
        ncc = _local_ncc(cv2.GaussianBlur(y, (0, 0), 1.5), cv2.GaussianBlur(est.y, (0, 0), 1.5), max(15, w // 48))
        # Structure can only be compared where both have some: if this frame's area is blown
        # flat (lost) or the estimate is flat, the neighbours' own agreement decides alone.
        hf_own = cv2.boxFilter(np.abs(_hf(y)), -1, (15, 15))
        hf_est = cv2.boxFilter(np.abs(_hf(est.y)), -1, (15, 15))
        flat = (hf_est < 1.0) | (hf_own < 0.6 * hf_est)
        trust = np.where(flat, 1.0, np.clip((ncc - 0.2) / 0.4, 0.0, 1.0)).astype(np.float32) * est.conf
        trust = cv2.GaussianBlur(trust, (0, 0), 3.0)
    lift = None
    if two and s.repair and not severe:   # whole-frame washouts go to the washout correction
        lv = (est.conf > 0.5) & (trust > 0.5)
        if prior is not None and prior.shape == (h, w):
            lv &= prior < 0.4
        lift = _row_lift_two(y, est, lv, float(np.clip(s.sensitivity, 0, 1)))
        if lift is not None:
            y = y - lift[:, None]
    sens = float(np.clip(s.sensitivity, 0, 1))
    uv_full = cv2.resize(uv, (w, h), interpolation=cv2.INTER_LINEAR)

    # ---------------------------------------------------------------- detection
    # Temporal: disagreement with the frame rebuilt from good neighbours.
    sig = 4.0
    if two:
        est_uv_full = cv2.resize(est.uv, (w, h), interpolation=cv2.INTER_LINEAR)
        dy = np.abs(y - est.y)
        duv = np.hypot(uv_full[..., 0] - est_uv_full[..., 0], uv_full[..., 1] - est_uv_full[..., 1])
        good = est.conf > 0.7
        if good.mean() > 0.05:
            sig = float(np.clip(np.median(dy[good]) * 1.4826, 1.5, 12.0))
        # Damage exists in this frame only: it must differ from EACH neighbour, not just from
        # their blend (thin real objects like wires or guard edges are often misplaced in
        # the blend, but match at least one sharp neighbour).
        if est.y_p is not None and est.y_f is not None:
            dy_s = np.minimum(np.abs(y - est.y_p), np.abs(y - est.y_f))
            up = cv2.resize(est.uv_p, (w, h), interpolation=cv2.INTER_LINEAR)
            uf = cv2.resize(est.uv_f, (w, h), interpolation=cv2.INTER_LINEAR)
            duv_s = np.minimum(np.hypot(uv_full[..., 0] - up[..., 0], uv_full[..., 1] - up[..., 1]),
                               np.hypot(uv_full[..., 0] - uf[..., 0], uv_full[..., 1] - uf[..., 1]))
            # A small spatial tolerance: compare with the best match in a 3x3 neighbourhood.
            dy_s = cv2.erode(dy_s, np.ones((3, 3), np.uint8))
            duv_s = cv2.erode(duv_s, np.ones((3, 3), np.uint8))
        else:
            dy_s, duv_s = dy, duv
        k = 4.5 - 2.0 * sens
        outlier = ((dy_s > max(12.0, k * sig)) | (duv_s > max(10.0, 0.8 * k * sig))) & (est.conf > 0.3)
    else:
        outlier = np.zeros((h, w), bool)
        dy_s = duv_s = None

    # Spatial: colour/luma sparkle = horizontal high-frequency energy well above normal.
    noise = _hf(y) + 1.5 * (_hf(uv_full[..., 0]) + _hf(uv_full[..., 1]))
    if two:
        # Reference detail from the sharp individual neighbours (the blend is softer, which
        # would make ordinary texture like roof tiles or foliage look like sparkle).
        if est.y_p is not None and est.y_f is not None:
            ref_noise = np.maximum(_hf(est.y_p), _hf(est.y_f)) + 1.5 * (_hf(est_uv_full[..., 0]) + _hf(est_uv_full[..., 1]))
        else:
            ref_noise = _hf(est.y) + 1.5 * (_hf(est_uv_full[..., 0]) + _hf(est_uv_full[..., 1]))
        ref_noise = cv2.boxFilter(ref_noise, -1, (31, 1)) + 2.0
    else:
        ref_noise = np.median(cv2.boxFilter(noise, -1, (31, 1)), axis=0, keepdims=True) + 2.0
    excess = cv2.boxFilter(noise, -1, (31, 1)) - ref_noise * (1.9 - 0.6 * sens)
    sparkle = excess > (6.0 - 2.0 * sens)
    if two:
        sparkle &= (dy_s > 1.5 * sig) | (duv_s > 6.0)   # sparkle is random: differs from both sides

    # Smooth colour/brightness streaks along a few scan lines (no sparkle, but clearly a
    # line that is neither like the rows above nor below, and not in the neighbour frames).
    va_c = np.maximum(_vertical_anomaly(uv_full, 3, 5), _vertical_anomaly(uv_full, 5, 8))
    va_y = np.maximum(_vertical_anomaly(y, 3, 5), _vertical_anomaly(y, 5, 8))
    streak = (va_c > (13.0 - 4.0 * sens)) | (va_y > (42.0 - 8.0 * sens))
    if two:
        # Must be absent where both neighbours agree on the content (rules out thin bright
        # objects like light strips that the estimate merely misplaced).
        streak &= (duv_s > max(9.0, 2.5 * sig)) & (est.conf > 0.5)
    else:
        streak &= va_c > (20.0 - 4.0 * sens)
    sparkle |= streak
    # The OSD/static layer is thin bright text by nature: never treat it as a damage cue.
    static_m = None
    if prior is not None and prior.shape == (h, w):
        static_m = prior > 0.4
    elif est is not None:
        static_m = est.static > 0.6
    if static_m is not None:
        sparkle &= ~static_m
        outlier &= ~static_m

    win = max(48, w // 12)
    valid = (~static_m).astype(np.float32) if static_m is not None else np.ones((h, w), np.float32)
    vden = np.maximum(cv2.boxFilter(valid, -1, (win, 3)), 1e-3)
    dens_s = cv2.boxFilter(sparkle.astype(np.float32), -1, (win, 3)) / vden * (vden > 0.25)
    dens_o = cv2.boxFilter(outlier.astype(np.float32), -1, (win, 3)) / vden * (vden > 0.25)
    row_s = dens_s.max(axis=1)
    cover = valid.mean(axis=1)
    row_o = (dens_o * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)  # thick bands: whole width
    # Rows that are mostly OSD/prop guard carry no evidence of their own: take the verdict of
    # the nearest row that does (so a washed-out bottom band reaches the frame edge).
    weak = cover < 0.25
    if weak.any() and (~weak).any():
        idx = np.where(~weak, np.arange(h), 0)
        fwd = np.maximum.accumulate(idx)
        idx_b = np.where(~weak, np.arange(h), h - 1)
        bwd = np.minimum.accumulate(idx_b[::-1])[::-1]
        src = np.where(np.abs(np.arange(h) - fwd) <= np.abs(bwd - np.arange(h)), fwd, bwd)
        src = np.where(weak & (~weak[fwd] | ~weak[bwd]), src, np.arange(h))
        row_s = row_s[src]
        row_o = row_o[src]
    thin_rows = row_s > (0.45 if suspect else 0.55)
    thick_rows = (row_o > 0.55) & two
    if not suspect:
        thick_rows &= row_o > 0.75                   # frames that scanned clean: strong evidence only
    rows = thin_rows | thick_rows
    # Close 1-2 row gaps inside a damaged band.
    rows = cv2.morphologyEx(rows.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))[:, 0].astype(bool)

    presence = osd_presence(y, osd_ref)
    frac_rows = float(rows.mean())
    # Classify each thick band: "lost" (detail gone: blown white, noise) gets its rows
    # replaced; "lifted" (detail still there, just washed out) gets corrected in place.
    lost_rows = np.zeros(h, bool)
    lifted_rows = np.zeros(h, bool)
    if two:
        nm = ~static_m if static_m is not None else np.ones((h, w), bool)
        blur_c = cv2.blur(y, (9, 9))
        blur_e = cv2.blur(est.y, (9, 9))
        seg = max(6, h // 60)
        for a_, b_ in _runs(rows):
            if b_ - a_ + 1 <= max(12, h // 36):
                continue
            # Judge in short row segments: a noise line at the edge of a washed band must not
            # be averaged away by the merely lifted rows next to it.
            for s0 in range(a_, b_ + 1, seg):
                s1 = min(b_, s0 + seg - 1)
                if row_s[s0:s1 + 1].max() > 0.45:
                    lost_rows[s0:s1 + 1] = True
                    continue
                sel = nm[s0:s1 + 1]
                if sel.mean() < 0.2:
                    lost_rows[s0:s1 + 1] = lost_rows[max(0, s0 - 1)]
                    continue
                hc = np.abs(y[s0:s1 + 1][sel] - blur_c[s0:s1 + 1][sel]).mean()
                he = np.abs(est.y[s0:s1 + 1][sel] - blur_e[s0:s1 + 1][sel]).mean()
                ratio = hc / (he + 0.5)
                if ratio < 0.45 or ratio > 2.5:      # flat white, or pure noise
                    lost_rows[s0:s1 + 1] = True
                else:
                    lifted_rows[s0:s1 + 1] = True
    # Whole-frame replacement only on real signal loss: most rows unrecoverable, or the
    # OSD wiped out together with the picture.
    signal_lost = two and (float(lost_rows.mean()) > 0.6
                           or (frac_rows > 0.5 and (presence is None or presence < 0.45)
                               and float(lifted_rows.mean()) < 0.5)
                           or (severe and presence is not None and presence < 0.25 and frac_rows > 0.4))
    washed = two and suspect and not signal_lost and lifted_rows.mean() > 0.12

    def pack(oy, ouv):
        return Planes(_to_int(oy, cur.scale, info.bits, info.dtype),
                      _to_int(ouv[..., 0], cur.scale, info.bits, info.dtype),
                      _to_int(ouv[..., 1], cur.scale, info.bits, info.dtype))

    def result(planes, action, frac, mask=None):
        dbg = None
        if debug:
            z = np.zeros((h, w), np.float32)
            dbg = {"mask": mask if mask is not None else z,
                   "confidence": est.conf if est is not None else z,
                   "osd": est.static if est is not None else (prior if prior is not None else z),
                   "estimate": pack(est.fill_y, est.uv) if est is not None else None,
                   "osd_presence": presence, "frac_rows": frac_rows}
        return RestoreResult(planes, action, frac, dbg)

    # High quality: rebuild content with the learned interpolator, but only where the
    # estimate's pixels will actually be used (it's the expensive part).
    if refine is not None and two and (signal_lost or washed or lost_rows.any()):
        try:
            ry, ruv = refine(P, F, t, est.static)
            est = Estimate(ry, ruv, est.conf, est.static, True, est.y_p, est.y_f, est.uv_p, est.uv_f, None)
        except Exception:  # noqa: BLE001 - fall back to the classical estimate
            pass

    if s.replace_frames and signal_lost:
        return result(pack(est.fill_y, est.uv), "replaced", 1.0, np.ones((h, w), np.float32))
    one_sided_lost = False
    if est is not None and not two and severe and presence is not None and presence < 0.25:
        # Only a neighbour on one side (clip start/end, long dropout): judge on brightness
        # only, so a frame that merely lost its colour isn't frozen.
        dy1 = np.abs(y - est.y)
        out1 = (dy1 > 30.0) & (valid > 0)
        one_sided_lost = float(out1.mean()) > 0.5
    if s.replace_frames and one_sided_lost:
        return result(pack(est.fill_y, est.uv), "replaced", 1.0, np.ones((h, w), np.float32))

    out_y = y.copy()
    out_uv = uv.copy()
    rep = np.zeros((h, w), np.float32)
    action = "kept"
    if lift is not None:
        rep[np.abs(lift) > 1.5] = 0.5
        action = "repaired"

    if s.replace_frames and washed:
        out_y, out_uv, used = _tone_transfer(y, uv, est, static_m)
        rep = np.maximum(rep, np.clip(used + 0.25, 0, 1))
        action = "corrected"
        # Lost bands and thin lines remain for the band repair below.
        rows = rows & ~lifted_rows
        y = out_y
        uv = out_uv
        uv_full = cv2.resize(uv, (w, h), interpolation=cv2.INTER_LINEAR)

    # ---------------------------------------------------------------- band repair
    row_c = None
    if two:
        # 80th percentile, so colour errors over part of the width count too.
        row_c = np.percentile(np.hypot(uv_full[..., 0] - est_uv_full[..., 0], uv_full[..., 1] - est_uv_full[..., 1]), 80, axis=1)
        c_base = float(np.median(row_c))
    if s.repair and rows.any():
        thin_max = max(12, h // 36)
        static = est.static if est is not None else (prior if prior is not None else np.zeros((h, w), np.float32))
        sy = h // ch if ch else 1
        # 1) Extended band intervals, then merge overlapping/touching ones: processing two
        #    overlapping bands one after the other leaves a step where they meet.
        spans = []
        for a, b in _runs(rows):
            a0, b0 = max(0, a - 3), min(h - 1, b + 3)          # colour bleeds a few rows
            if row_c is not None:
                # Follow the colour error further while the rows next to the band still carry it.
                k = 0
                while a0 > 0 and k < 6 and row_c[a0 - 1] > c_base + 4.0:
                    a0 -= 1
                    k += 1
                k = 0
                while b0 < h - 1 and k < 6 and row_c[b0 + 1] > c_base + 4.0:
                    b0 += 1
                    k += 1
            if spans and a0 <= spans[-1][1] + 3:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b0), min(spans[-1][2], a), max(spans[-1][3], b))
            else:
                spans.append((a0, b0, a, b))

        blur_y = cv2.blur(y, (9, 9))
        for a0, b0, a, b in spans:
            n = b0 - a0 + 1
            yb = y[a0:b0 + 1]
            hf_c = float(np.mean(_hf(yb)))
            near = [r for r in list(range(max(0, a0 - 12), a0)) + list(range(b0 + 1, min(h, b0 + 13)))
                    if not rows[r]]
            hf_n = float(np.mean(_hf(y[near]))) if near else hf_c
            if two:
                hf_r = float(np.mean(_hf(est.y[a0:b0 + 1])))
                dev = float(np.median(np.abs(yb - est.y[a0:b0 + 1])))
            else:
                hf_r = hf_n
                dev = 0.0
            # Per-row "lost" weight (detail gone, pure noise, or brightness far off even after
            # the capped lift correction), judged in short segments and blended smoothly, so
            # a band can be partly lost and partly intact without a visible step.
            lost_r = np.zeros(n, np.float32)
            if two:
                seg = max(6, h // 60)
                for s0 in range(0, n, seg):
                    s1 = min(n, s0 + seg)
                    ys = yb[s0:s1]
                    hfs = float(np.mean(np.abs(ys - blur_y[a0 + s0:a0 + s1])))
                    hfn = float(np.mean(np.abs(y[near] - blur_y[near]))) if near else hfs
                    tr = trust[a0 + s0:a0 + s1] > 0.5
                    dv = float(np.median(np.abs(ys - est.y[a0 + s0:a0 + s1])[tr])) if tr.mean() > 0.3 else 0.0
                    if hfs < 0.5 * hfn - 0.3 or hfs > 3.0 * hfn + 2.0 or dv > 25.0:
                        lost_r[s0:s1] = 1.0
                # Smooth hand-over between lost and intact rows, but never weaken a lost row
                # (the transition line at a lost band's edge must be fully replaced).
                lost_d = cv2.dilate(lost_r[:, None], np.ones((5, 1), np.uint8))[:, 0]
                lost_r = np.maximum(lost_r, cv2.GaussianBlur(lost_d[:, None], (1, 0), sigmaX=0.1, sigmaY=3.0)[:, 0])
            luma_bad = (hf_c > 1.6 * hf_r + 2.0 or dev > max(12.0, 3.0 * sig)
                        or (two and hf_c < 0.5 * hf_r - 0.5) or lost_r.max() > 0.5)
            # Wider bands: interpolating across them would streak, use the neighbour frames.
            thick = two and (n > thin_max or thick_rows[a:b + 1].any())
            if not thick and not thin_rows[a:b + 1].any():
                continue
            if not thick and n > thin_max:
                continue        # no usable neighbours: a tall vertical fill would only smear
            if thick and not refs_clean:
                # References are damaged themselves (long dropout): keep this frame's own
                # brightness (just de-speckled); only colour comes from the references.
                lost_r = np.zeros_like(lost_r)
            if thick:
                # Neighbour-frame content, brightness-matched to the intact rows next to it.
                fy = est.fill_y[a0:b0 + 1].copy()
                fuv = cv2.resize(est.uv, (w, h), interpolation=cv2.INTER_LINEAR)[a0:b0 + 1]
                ref_rows = [r for r in (list(range(max(0, a0 - 8), a0)) + list(range(b0 + 1, min(h, b0 + 9))))
                            if not rows[r]]
                if ref_rows:
                    off = (y[ref_rows] - est.y[ref_rows]).mean(axis=0)
                    off = cv2.blur(off[None], (61, 1))[0]
                    fy += np.clip(off, -40, 40)[None]
                    offc = (uv_full[ref_rows] - cv2.resize(est.uv, (w, h), interpolation=cv2.INTER_LINEAR)[ref_rows]).mean(axis=0)
                    offc = cv2.blur(offc[None], (61, 1))[0]
                    fuv = fuv + np.clip(offc, -20, 20)[None]
                if thick_rows[a:b + 1].any():
                    m_band = np.ones((n, w), np.float32)
                else:
                    d = np.maximum(dens_s[a:b + 1].max(axis=0), dens_o[a:b + 1].max(axis=0))
                    m_band = np.clip((d - 0.2) / 0.25, 0.0, 1.0)
                    m_band = cv2.dilate(m_band[None], np.ones((1, 31), np.uint8))[0]
                    m_band = np.repeat(m_band[None], n, axis=0)
                if luma_bad:
                    # Intact rows: the frame's own luma, de-speckled (correct geometry and
                    # timing); the estimate only fills sparkle lines. Lost rows: the estimate.
                    own = cv2.medianBlur(np.clip(yb, 0, 255).astype(np.uint8), 3).astype(np.float32)
                    # Washouts are rarely uniform across the width: correct the band's low-
                    # frequency brightness toward the neighbours in 2D, keeping its own detail.
                    cb = trust[a0:b0 + 1]
                    sgl = max(8.0, w / 60.0)
                    numl = cv2.GaussianBlur((est.y[a0:b0 + 1] - own) * cb, (0, 0), sgl)
                    denl = cv2.GaussianBlur(cb, (0, 0), sgl)
                    own = own + np.clip(numl / np.maximum(denl, 0.05), -60, 60) * np.clip(denl * 3, 0, 1)
                    line = (row_s[a0:b0 + 1] > 0.45).astype(np.float32)
                    line = cv2.GaussianBlur(cv2.dilate(line[:, None], np.ones((3, 1), np.uint8)),
                                            (1, 0), sigmaX=0.1, sigmaY=1.0)[:, 0]
                    # Neighbour content only where it structurally matches this frame.
                    tb = np.clip(trust[a0:b0 + 1] * 2.0, 0.0, 1.0)
                    if not refs_clean:
                        tb = tb * 0.0   # damaged references: their brightness is not trusted
                    # Lost rows are replaced in any case (nothing usable is left in them);
                    # sparkle lines only where the neighbours fit.
                    use_est = np.maximum(lost_r[:, None] * (1.0 if refs_clean else 0.0), line[:, None] * tb)
                    # Sparkle lines where the neighbours don't fit: fill from own rows above/below.
                    if line.max() > 0.3:
                        own_l = own.copy()
                        for la, lb in _runs(line > 0.3):
                            if lb - la + 1 > thin_max:
                                continue    # tall: a vertical fill would smear
                            fill = _vertical_fill(own, la, lb, line > 0.3, 1.5)
                            if fill is not None:
                                own_l[la:lb + 1] = fill
                        lw = line[:, None] * (1 - tb)
                        own = own * (1 - lw) + own_l * lw
                    # Match the neighbour content to the frame's own intact rows inside the band
                    # (per column, smooth), so the hand-over from own to neighbour has no step.
                    intact = (lost_r < 0.15) & (line < 0.15)
                    need = np.maximum(lost_r, line)
                    if intact.sum() >= 4 and need.max() > 0.3:
                        idx = np.flatnonzero(intact)
                        lost_idx = np.flatnonzero(need >= 0.15)
                        # Per lost row, use the intact rows nearest to it (above and below).
                        off_rows = np.zeros((n, w), np.float32)
                        for r_ in lost_idx:
                            nearest = idx[np.argsort(np.abs(idx - r_))[:6]]
                            off_rows[r_] = (own[nearest] - fy[nearest]).mean(axis=0)
                        off_rows = cv2.blur(off_rows, (61, 1))
                        off_rows = cv2.GaussianBlur(off_rows, (1, 0), sigmaX=0.1, sigmaY=3.0)
                        fy = fy + np.clip(off_rows, -40, 40) * (need[:, None] > 0.01)
                    fy = fy * use_est + own * (1 - use_est)
            else:
                fy = _vertical_fill(y, a0, b0, rows, 1.5)
                fuv = _vertical_fill(uv_full, a0, b0, rows, 3.0)
                if fy is None:
                    continue
                # Only the damaged stretch of the row (lines can be partial width).
                d = np.maximum(dens_s[a:b + 1].max(axis=0), dens_o[a:b + 1].max(axis=0))
                m_band = np.clip((d - 0.2) / 0.25, 0.0, 1.0)
                m_band = cv2.dilate(m_band[None], np.ones((1, 15), np.uint8))[0]
                m_band = np.repeat(m_band[None], n, axis=0)
                if est is not None:
                    # Screen-static parts (OSD, prop guards) from the nearest good frame instead.
                    st = static[a0:b0 + 1, :, None] if fuv.ndim == 3 else static[a0:b0 + 1]
                    fy = fy * (1 - static[a0:b0 + 1]) + est.fill_y[a0:b0 + 1] * static[a0:b0 + 1]
                    euv = cv2.resize(est.uv, (w, h), interpolation=cv2.INTER_LINEAR)[a0:b0 + 1]
                    fuv = fuv * (1 - st) + euv * st
            # Soft vertical edges so the seam doesn't show: full strength on the damaged rows
            # themselves (a..b), fading only in the margin outside them, so no remnant of the
            # damaged line survives at the band's edge.
            rows_i = np.arange(a0, b0 + 1)
            fe = 3.0 if thin_max >= n else 5.0
            dist_out = np.maximum(np.maximum(a - rows_i, rows_i - b), 0).astype(np.float32)
            edge_w = np.clip(1.0 - dist_out / (fe + 1.0), 0.25, 1.0)
            m_band = m_band * edge_w[:, None]
            rep[a0:b0 + 1] = np.maximum(rep[a0:b0 + 1], m_band)
            if luma_bad:
                out_y[a0:b0 + 1] = out_y[a0:b0 + 1] * (1 - m_band) + fy * m_band
            uv_band = out_uv[a0 // sy:(b0 // sy) + 1]
            m_c = m_band
            if thick and trust is not None:
                # Colour from the neighbours only where their structure matches this frame;
                # elsewhere this frame's own colour, de-speckled.
                tb_c = np.clip(trust[a0:b0 + 1] * 2.0, 0.0, 1.0)
                tb_c = np.maximum(tb_c, lost_r[:, None])
                m_c = m_band * tb_c
            cm = cv2.resize(m_c, (cw, uv_band.shape[0]), interpolation=cv2.INTER_AREA)[..., None]
            cf = cv2.resize(fuv, (cw, uv_band.shape[0]), interpolation=cv2.INTER_AREA)
            out_uv[a0 // sy:(b0 // sy) + 1] = uv_band * (1 - cm) + cf * cm
            action = "repaired" if action == "kept" else action

    if s.repair and suspect:
        keep_m = static_m if static_m is not None else None
        out_y, out_uv, imp = _remove_impulses(out_y, out_uv, sens, keep_m)
        if imp.any():
            rep = np.maximum(rep, imp.astype(np.float32) * 0.5)
            if action == "kept" or action == "denoised":
                action = "repaired"
    # ---------------------------------------------------------------- colour patches
    # Colour blotches (casts, smears) that aren't row-shaped: colour only, and only where
    # both neighbours agree on the colour and the brightness lines up (picture aligned).
    if s.repair and two and est.uv_p is not None and est.uv_f is not None:
        conf_c = cv2.resize(est.conf, (cw, ch), interpolation=cv2.INTER_AREA)
        dy_c = cv2.resize(np.abs(out_y - est.y), (cw, ch), interpolation=cv2.INTER_AREA)
        pf = np.hypot(est.uv_p[..., 0] - est.uv_f[..., 0], est.uv_p[..., 1] - est.uv_f[..., 1])
        ok = (pf < 6.0) & (conf_c > 0.5) & (dy_c < max(10.0, 3.0 * sig))
        if static_m is not None:
            ok &= ~cv2.resize(static_m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)
        # Smooth colour offset to the neighbours, measured only where they're trustworthy.
        okf = ok.astype(np.float32)
        sg = max(3.0, cw / 90.0)
        num = cv2.GaussianBlur((est.uv - out_uv) * okf[..., None], (0, 0), sg)
        den = cv2.GaussianBlur(okf, (0, 0), sg)[..., None]
        off = num / np.maximum(den, 1e-3)
        # The cast must be against each neighbour (a colour drift that the next frame keeps,
        # like auto white balance, is camera behaviour, not damage).
        def side_off(nb):
            nn = cv2.GaussianBlur((nb - out_uv) * okf[..., None], (0, 0), sg)
            return np.hypot(*(nn / np.maximum(den, 1e-3)).transpose(2, 0, 1))
        dev_s = np.minimum(side_off(est.uv_p), side_off(est.uv_f))
        base = float(np.median(dev_s[ok])) if ok.any() else 0.0
        thr_c = max(8.0, base + 6.0 - 2.0 * sens)
        region = (dev_s > thr_c) & (den[..., 0] > 0.4)
        region = cv2.boxFilter(region.astype(np.float32), -1, (9, 9)) > 0.5
        if region.any():
            wgt = np.clip((dev_s - 0.6 * thr_c) / (0.6 * thr_c), 0.0, 1.0) * \
                cv2.GaussianBlur(cv2.dilate(region.astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), sg)
            out_uv = out_uv + (wgt[..., None] * off)
            rep = np.maximum(rep, cv2.resize(wgt, (w, h), interpolation=cv2.INTER_LINEAR) * 0.6)
            if action == "kept":
                action = "repaired"

    # ---------------------------------------------------------------- grain
    if two and (s.denoise > 0 or s.chroma_denoise > 0):
        agree = np.clip(1.0 - (dy - 1.5 * sig) / (2.0 * sig), 0.0, 1.0) * est.conf * (1 - rep)
        if s.denoise > 0:
            # Temporal median of (frame, previous, next), each a sharp single frame: removes
            # grain without the softening of an average, and one deviating neighbour can't
            # pull this frame along.
            if est.y_p is not None and est.y_f is not None:
                target = np.median(np.stack([out_y, est.y_p, est.y_f]), axis=0)
            else:
                target = est.fill_y
            out_y = out_y + (0.6 * float(np.clip(s.denoise, 0, 1)) * agree) * (target - out_y)
        if s.chroma_denoise > 0:
            cd = float(np.clip(s.chroma_denoise, 0, 1))
            ac = cv2.resize(agree, (cw, ch), interpolation=cv2.INTER_AREA)
            duv_c = np.hypot(uv[..., 0] - est.uv[..., 0], uv[..., 1] - est.uv[..., 1])
            cagree = ac * np.clip(1.0 - (duv_c - 2.0 * sig) / (3.0 * sig), 0.0, 1.0)
            out_uv = out_uv + (0.6 * cd * cagree)[..., None] * (est.uv - out_uv)
        if action == "kept":
            action = "denoised"
    if s.chroma_denoise > 0:
        cd = float(np.clip(s.chroma_denoise, 0, 1))
        sm = np.dstack([cv2.bilateralFilter(out_uv[..., i], 5, 4.0 + 8.0 * cd, 3.0) for i in range(2)])
        out_uv = out_uv + 0.8 * cd * (sm - out_uv)

    return result(pack(out_y, out_uv), action, float(np.mean(rep > 0.3)), rep)
