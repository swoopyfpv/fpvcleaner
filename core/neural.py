"""Optional neural models for the High-quality mode.

- RIFE (HDv3) rebuilds frames/bands from the nearest good frames (learned frame interpolation).
- FastDVDnet removes grain using 5 consecutive frames (learned video denoising).

Torch is optional: without it the app runs in Standard quality and says so.
Device order: Apple GPU (MPS) -> CUDA -> CPU.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .media import VideoInfo

MODELS = Path(__file__).resolve().parents[1] / "models"
RIFE_WEIGHTS = MODELS / "rife_hdv3.pkl"
FDV_WEIGHTS = MODELS / "fastdvdnet_clipped.pth"

_lock = threading.Lock()
_infer = threading.Lock()  # one inference at a time: GPU backends dislike concurrent use
_state: dict = {}


def status() -> dict:
    """Whether HQ mode can run here, and on what."""
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - any import failure means: not available
        return {"available": False, "reason": "PyTorch is not installed (double-click install-hq.command)."}
    missing = [p.name for p in (RIFE_WEIGHTS, FDV_WEIGHTS) if not p.exists()]
    if missing:
        return {"available": False, "reason": "Model files missing: " + ", ".join(missing)}
    return {"available": True, "device": _device_name(), "note": _state.get("fallback")}


def _device():
    import torch
    if "device" not in _state:
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            _state["device"] = torch.device("mps")
        elif torch.cuda.is_available():
            _state["device"] = torch.device("cuda")
        else:
            _state["device"] = torch.device("cpu")
    return _state["device"]


def _device_name() -> str:
    d = _device()
    return {"mps": "Apple GPU (Metal)", "cuda": "NVIDIA GPU (CUDA)"}.get(d.type, "CPU")


def _fallback_to_cpu(err: Exception) -> bool:
    """An op not supported on the GPU backend: switch everything to CPU once and retry."""
    import torch
    if _state.get("device") is not None and _state["device"].type != "cpu":
        _state.clear()
        _state["device"] = torch.device("cpu")
        _state["fallback"] = f"GPU error, using CPU: {err}"[:200]
        return True
    return False


def _guarded(fn):
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except RuntimeError as e:
            if _fallback_to_cpu(e):
                return fn(*a, **k)
            raise
    wrap.__name__ = fn.__name__
    wrap.__doc__ = fn.__doc__
    return wrap


def _strip_module(sd: dict) -> dict:
    return {k.replace("module.", ""): v for k, v in sd.items()}


def _rife():
    with _lock:
        if "rife" not in _state:
            import torch
            from .nn.rife_ifnet import IFNet
            dev = _device()
            net = IFNet(dev)
            sd = torch.load(RIFE_WEIGHTS, map_location="cpu", weights_only=False)
            net.load_state_dict(_strip_module(sd), strict=False)
            _state["rife"] = net.to(dev).eval()
        return _state["rife"]


def _fdv():
    with _lock:
        if "fdv" not in _state:
            import torch
            from .nn.fastdvdnet_arch import FastDVDnet
            dev = _device()
            net = FastDVDnet(num_input_frames=5)
            sd = torch.load(FDV_WEIGHTS, map_location="cpu", weights_only=False)
            net.load_state_dict(_strip_module(sd))
            _state["fdv"] = net.to(dev).eval()
        return _state["fdv"]


# ------------------------------------------------------------------ colour

_MATRIX = {"bt709": (0.2126, 0.0722), "bt470bg": (0.299, 0.114), "smpte170m": (0.299, 0.114),
           "bt2020nc": (0.2627, 0.0593), "bt2020c": (0.2627, 0.0593), "smpte240m": (0.212, 0.087)}


def yuv_to_rgb(y: np.ndarray, uv: np.ndarray, info: VideoInfo) -> np.ndarray:
    """y (h,w) and uv (ch,cw,2) in 8-bit units -> RGB float32 (h,w,3) in [0,1] (source matrix)."""
    h, w = y.shape
    u = cv2.resize(uv[..., 0], (w, h), interpolation=cv2.INTER_LINEAR)
    v = cv2.resize(uv[..., 1], (w, h), interpolation=cv2.INTER_LINEAR)
    if info.color_range == "pc":
        yn, un, vn = y / 255.0, (u - 128.0) / 255.0, (v - 128.0) / 255.0
    else:
        yn, un, vn = (y - 16.0) / 219.0, (u - 128.0) / 224.0, (v - 128.0) / 224.0
    kr, kb = _MATRIX.get(info.color_space, _MATRIX["bt709"])
    kg = 1.0 - kr - kb
    r = yn + 2.0 * (1.0 - kr) * vn
    b = yn + 2.0 * (1.0 - kb) * un
    g = (yn - kr * r - kb * b) / kg
    return np.clip(np.dstack([r, g, b]), 0.0, 1.0).astype(np.float32)


def rgb_to_yuv(rgb: np.ndarray, info: VideoInfo) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of yuv_to_rgb. Returns y (h,w), uv (ch,cw,2) in 8-bit units."""
    kr, kb = _MATRIX.get(info.color_space, _MATRIX["bt709"])
    kg = 1.0 - kr - kb
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yn = kr * r + kg * g + kb * b
    un = (b - yn) / (2.0 * (1.0 - kb))
    vn = (r - yn) / (2.0 * (1.0 - kr))
    if info.color_range == "pc":
        y, u, v = yn * 255.0, un * 255.0 + 128.0, vn * 255.0 + 128.0
    else:
        y, u, v = yn * 219.0 + 16.0, un * 224.0 + 128.0, vn * 224.0 + 128.0
    cw, ch = info.chroma_size
    uv = np.dstack([cv2.resize(u, (cw, ch), interpolation=cv2.INTER_AREA),
                    cv2.resize(v, (cw, ch), interpolation=cv2.INTER_AREA)])
    return y.astype(np.float32), uv.astype(np.float32)


def _to_tensor(rgb: np.ndarray):
    import torch
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].to(_device())


def _from_tensor(t) -> np.ndarray:
    return t[0].detach().float().cpu().numpy().transpose(1, 2, 0)


def _pad(t, mult: int):
    import torch.nn.functional as F
    h, w = t.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    if ph or pw:
        t = F.pad(t, (0, pw, 0, ph), mode="replicate")
    return t, h, w


# ------------------------------------------------------------------ RIFE

@_guarded
def interpolate(rgb0: np.ndarray, rgb1: np.ndarray, t: float) -> np.ndarray:
    """Frame at time t (0..1) between rgb0 and rgb1. RGB float [0,1], (h,w,3)."""
    import torch
    net = _rife()
    h0, w0 = rgb0.shape[:2]
    scale = 1.0 if w0 <= 1280 else (0.5 if w0 <= 2560 else 0.25)
    with _infer, torch.inference_mode():
        a, h, w = _pad(_to_tensor(rgb0), int(64 / scale))
        b, _, _ = _pad(_to_tensor(rgb1), int(64 / scale))
        scale_list = [8 / scale, 4 / scale, 2 / scale, 1 / scale]
        _, _, merged = net(torch.cat((a, b), 1), float(t), scale_list)
        out = merged[3][..., :h, :w]
    return np.clip(_from_tensor(out), 0.0, 1.0)


# ------------------------------------------------------------------ FastDVDnet

@_guarded
def denoise(rgbs: list[np.ndarray], sigma: float) -> np.ndarray:
    """Denoise the centre of 5 consecutive RGB frames. sigma in 8-bit units."""
    import torch
    net = _fdv()
    with _infer, torch.inference_mode():
        x = torch.cat([_to_tensor(f) for f in rgbs], 1)
        x, h, w = _pad(x, 4)
        nm = torch.full((1, 1, x.shape[-2], x.shape[-1]), float(sigma) / 255.0, device=x.device)
        out = torch.clamp(net(x, nm), 0.0, 1.0)[..., :h, :w]
    return _from_tensor(out)


# ------------------------------------------------------------------ pipeline helpers

def rife_estimate_hook(info: VideoInfo):
    """Hook for restore_frame: replaces the classical estimate with a RIFE one."""
    def hook(P, F, t: float, static: np.ndarray):
        r = interpolate(yuv_to_rgb(P.y, P.uv, info), yuv_to_rgb(F.y, F.uv, info), t)
        y, uv = rgb_to_yuv(r, info)
        near = P if t <= 0.5 else F
        # Screen-static layer (OSD, prop guards) from the nearest good frame, never interpolated.
        y = y * (1 - static) + near.y * static
        cw, ch = info.chroma_size
        sc = cv2.resize(static, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
        uv = uv * (1 - sc) + near.uv * sc
        return y, uv
    return hook


def sigma_for(strength: float) -> float:
    """Grain-reduction slider (0..1) -> FastDVDnet noise level (8-bit units)."""
    return 3.0 + 17.0 * float(np.clip(strength, 0.0, 1.0))


class StreamDenoiser:
    """FastDVDnet over a stream of repaired frames.

    Each output frame is denoised from a 5-frame window (t-2..t+2), mirrored at the clip
    ends. push() returns the frames that became ready, flush() the rest at the end.
    """

    def __init__(self, info: VideoInfo, strength: float, static: np.ndarray | None = None):
        self.info = info
        self.sigma = sigma_for(strength)
        self.keep = None
        if static is not None and static.shape == (info.height, info.width):
            self.keep = np.clip(static * 0.8, 0.0, 0.8)  # keep OSD text crisp
        self.frames: dict[int, tuple] = {}   # absolute index -> (y, uv, rgb)
        self.count = 0                       # frames pushed
        self.next_out = 0                    # next frame to emit
        self.cache: dict = {}
        self.tens: dict = {}
        self.nm = None

    def _src(self, j: int, last: int | None) -> int:
        if j < 0:
            j = -j
        if last is not None and j > last:
            j = 2 * last - j
        return max(0, j if last is None else min(j, last))

    def _stage1(self, idxs: tuple):
        """First FastDVDnet stage on a frame triplet, cached: consecutive output frames
        share two of their three triplets, which halves the work in a stream."""
        hit = self.cache.get(idxs)
        if hit is None:
            import torch
            net = _fdv()
            with _infer, torch.inference_mode():
                x = [self._tensor(k) for k in idxs]
                hit = net.temp1(x[0], x[1], x[2], self._noise(x[0]))
            self.cache[idxs] = hit
            if len(self.cache) > 6:
                self.cache.pop(next(iter(self.cache)))
        return hit

    def _tensor(self, k: int):
        t = self.tens.get(k)
        if t is None:
            t, _, _ = _pad(_to_tensor(self.frames[k][2]), 4)
            self.tens[k] = t
        return t

    def _noise(self, like):
        import torch
        if self.nm is None or self.nm.shape[-2:] != like.shape[-2:]:
            self.nm = torch.full((1, 1) + tuple(like.shape[-2:]), self.sigma / 255.0, device=like.device)
        return self.nm

    def _emit(self, i: int, last: int | None):
        try:
            return self._emit_once(i, last)
        except RuntimeError as e:
            if _fallback_to_cpu(e):
                self.cache.clear()
                self.tens.clear()
                self.nm = None
                return self._emit_once(i, last)
            raise

    def _emit_once(self, i: int, last: int | None):
        import torch
        from .media import Planes
        src = [self._src(i + d, last) for d in (-2, -1, 0, 1, 2)]
        a = self._stage1(tuple(src[0:3]))
        b = self._stage1(tuple(src[1:4]))
        c = self._stage1(tuple(src[2:5]))
        with _infer, torch.inference_mode():
            out = torch.clamp(_fdv().temp2(a, b, c, self._noise(a)), 0.0, 1.0)
        h, w = self.frames[i][0].shape
        den = _from_tensor(out[..., :h, :w])
        y0, uv0, _ = self.frames[i]
        y, uv = rgb_to_yuv(den, self.info)
        if self.keep is not None:
            y = y * (1 - self.keep) + y0 * self.keep
            cw, ch = self.info.chroma_size
            kc = cv2.resize(self.keep, (cw, ch), interpolation=cv2.INTER_AREA)[..., None]
            uv = uv * (1 - kc) + uv0 * kc
        sc = float(1 << (self.info.bits - 8))
        hi = (1 << self.info.bits) - 1
        q = lambda a: np.clip(np.rint(a * sc), 0, hi).astype(self.info.dtype)
        for k in [k for k in self.frames if k < i - 2]:
            del self.frames[k]
            self.tens.pop(k, None)
        return Planes(q(y), q(uv[..., 0]), q(uv[..., 1]))

    def push(self, planes) -> list:
        sc = float(1 << (self.info.bits - 8))
        y = planes.y.astype(np.float32) / sc
        uv = np.dstack([planes.u, planes.v]).astype(np.float32) / sc
        self.frames[self.count] = (y, uv, yuv_to_rgb(y, uv, self.info))
        self.count += 1
        out = []
        while self.next_out + 2 < self.count:
            out.append(self._emit(self.next_out, None))
            self.next_out += 1
        return out

    def flush(self) -> list:
        out = []
        last = self.count - 1
        while self.next_out < self.count:
            out.append(self._emit(self.next_out, last))
            self.next_out += 1
        return out
