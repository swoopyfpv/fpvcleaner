"""FFmpeg/ffprobe I/O.

Frames travel as planar YUV in the source's own bit depth and chroma
subsampling, so untouched pixels survive the round trip bit-exactly and no
RGB/colour-matrix conversion ever happens on the processing path.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np


class MediaError(RuntimeError):
    pass


def require_tools() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(f"{tool} not found. On macOS: brew install ffmpeg")


@lru_cache(maxsize=1)
def ffmpeg_version() -> str:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True, timeout=10).stdout
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def _fps_mode_supported() -> bool:
    """`-fps_mode` exists on FFmpeg >= 5.1, older builds only know `-vsync`."""
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.1",
         "-fps_mode", "passthrough", "-f", "null", "-"],
        capture_output=True, timeout=15,
    )
    return probe.returncode == 0


def _timing_args(info: "VideoInfo") -> list[str]:
    """CFR sources: pass frames through 1:1 (no dup/drop). VFR sources: normalise to CFR."""
    flag = "-fps_mode" if _fps_mode_supported() else "-vsync"
    if info.vfr:
        return [flag, "cfr", "-r", str(info.fps)]
    return [flag, "passthrough"]


@dataclass
class VideoInfo:
    path: Path
    width: int              # decoded (display) size, rotation applied
    height: int
    fps: Fraction
    duration: float
    frames: int             # estimate at the normalised CFR rate
    pix_fmt: str            # source pixel format
    bits: int               # 8, 10, 12
    chroma: str             # "420", "422", "444"
    color_range: str        # "tv" or "pc"
    color_space: str
    color_primaries: str
    color_transfer: str
    codec: str
    rotation: int
    audio_codec: str | None
    vfr: bool
    work_fmt: str = field(init=False)

    def __post_init__(self):
        base = {"420": "yuv420p", "422": "yuv422p", "444": "yuv444p"}[self.chroma]
        self.work_fmt = base if self.bits == 8 else f"{base}{self.bits}le"

    @property
    def dtype(self):
        return np.uint8 if self.bits == 8 else np.dtype("<u2")

    @property
    def chroma_size(self) -> tuple[int, int]:
        """(cw, ch) of each chroma plane."""
        sx = 2 if self.chroma in ("420", "422") else 1
        sy = 2 if self.chroma == "420" else 1
        return (self.width + sx - 1) // sx, (self.height + sy - 1) // sy

    @property
    def frame_bytes(self) -> int:
        cw, ch = self.chroma_size
        return (self.width * self.height + 2 * cw * ch) * np.dtype(self.dtype).itemsize

    @property
    def fps_float(self) -> float:
        return float(self.fps)

    def color_args(self) -> list[str]:
        """Tags that describe the frames we pipe (identical to the source)."""
        return ["-color_range", self.color_range, "-colorspace", self.color_space,
                "-color_primaries", self.color_primaries, "-color_trc", self.color_transfer]

    def public(self) -> dict:
        return {
            "width": self.width, "height": self.height, "fps": self.fps_float,
            "duration": self.duration, "frames": self.frames, "pix_fmt": self.pix_fmt,
            "bits": self.bits, "chroma": self.chroma, "color_range": self.color_range,
            "color_space": self.color_space, "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer, "codec": self.codec, "rotation": self.rotation,
            "audio_codec": self.audio_codec, "vfr": self.vfr,
        }


_KNOWN_SPACES = {"bt709", "bt470bg", "smpte170m", "bt2020nc", "bt2020c", "smpte240m", "fcc", "ycgco"}
_KNOWN_PRIM = {"bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film", "bt2020", "smpte428", "smpte431", "smpte432"}
_KNOWN_TRC = {"bt709", "gamma22", "gamma28", "smpte170m", "smpte240m", "linear", "iec61966-2-1",
              "iec61966-2-4", "bt2020-10", "bt2020-12", "smpte2084", "arib-std-b67", "bt1361e"}


def _frac(s: str | None) -> Fraction | None:
    if not s or s in ("0/0", "0"):
        return None
    try:
        f = Fraction(s)
        return f if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: Path) -> VideoInfo:
    require_tools()
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise MediaError(res.stderr.strip() or "ffprobe failed")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise MediaError("No video stream found")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)

    pix = v.get("pix_fmt") or "yuv420p"
    m = re.search(r"p(\d+)(le|be)?$", pix)
    bits = int(m.group(1)) if m else 8
    if bits not in (8, 10, 12):
        bits = 16 if bits > 12 else (10 if bits > 8 else 8)
        bits = min(bits, 12)
    if "444" in pix or pix.startswith(("rgb", "bgr", "gbr", "gray")):
        chroma = "444"
    elif "422" in pix:
        chroma = "422"
    else:
        chroma = "420"

    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    if not rotation and v.get("tags", {}).get("rotate"):
        rotation = int(v["tags"]["rotate"])
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    if abs(rotation) % 180 == 90:
        w, h = h, w
    if w <= 0 or h <= 0:
        raise MediaError("Could not read frame size")

    avg = _frac(v.get("avg_frame_rate"))
    rfr = _frac(v.get("r_frame_rate"))
    fps = avg or rfr or Fraction(30)
    if fps > 1000:  # bogus timebase-derived rates
        fps = rfr if rfr and rfr <= 1000 else Fraction(30)
    vfr = bool(avg and rfr and abs(float(avg) - float(rfr)) / float(rfr) > 0.01)

    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)
    if duration <= 0 and v.get("nb_frames"):
        duration = int(v["nb_frames"]) / float(fps)
    frames = max(1, int(round(duration * float(fps)))) if duration > 0 else int(v.get("nb_frames") or 0)

    full = pix.startswith("yuvj") or v.get("color_range") == "pc"
    space = v.get("color_space") if v.get("color_space") in _KNOWN_SPACES else None
    prim = v.get("color_primaries") if v.get("color_primaries") in _KNOWN_PRIM else None
    trc = v.get("color_transfer") if v.get("color_transfer") in _KNOWN_TRC else None
    hd = h >= 720 or w >= 1280
    default = "bt709" if hd else "smpte170m"

    return VideoInfo(
        path=path, width=w, height=h, fps=fps, duration=duration, frames=frames, pix_fmt=pix,
        bits=bits, chroma=chroma, color_range="pc" if full else "tv",
        color_space=space or ("bt709" if hd else "smpte170m"),
        color_primaries=prim or ("bt709" if hd else "smpte170m"),
        color_transfer=trc or default,
        codec=v.get("codec_name", "?"), rotation=rotation,
        audio_codec=a.get("codec_name") if a else None, vfr=vfr,
    )


@dataclass
class Planes:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray


def split_planes(buf: bytes | memoryview, info: VideoInfo) -> Planes:
    cw, ch = info.chroma_size
    arr = np.frombuffer(buf, dtype=info.dtype)
    ny = info.width * info.height
    nc = cw * ch
    y = arr[:ny].reshape(info.height, info.width)
    u = arr[ny:ny + nc].reshape(ch, cw)
    v = arr[ny + nc:ny + 2 * nc].reshape(ch, cw)
    return Planes(y, u, v)


def join_planes(p: Planes, info: VideoInfo) -> bytes:
    dt = info.dtype
    return b"".join(np.ascontiguousarray(x, dtype=dt).tobytes() for x in (p.y, p.u, p.v))


def _scale_filter(info: VideoInfo, width: int | None = None) -> list[str]:
    """Pixel-format conversion only (bit depth / packing). Range is pinned in and out,
    so FFmpeg never silently converts yuvj (full range) to limited range."""
    rng = "full" if info.color_range == "pc" else "limited"
    size = f"w={width}:h=-2:flags=area:" if width else ""
    pre = "setpts=PTS-STARTPTS," if info.vfr else ""
    return ["-vf", f"{pre}scale={size}in_range={rng}:out_range={rng},format={info.work_fmt}"]


def decode_cmd(info: VideoInfo, start: float | None = None, count: int | None = None,
               width: int | None = None) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start and start > 0:
        cmd += ["-ss", f"{start:.6f}"]  # input seek: fast and frame-accurate when transcoding
    cmd += ["-i", str(info.path), "-map", "0:v:0", "-an", "-sn", "-dn"]
    cmd += _timing_args(info)
    if count:
        cmd += ["-frames:v", str(int(count))]
    cmd += _scale_filter(info, width)
    cmd += ["-f", "rawvideo", "-pix_fmt", info.work_fmt, "pipe:1"]
    return cmd


def scaled_info(info: VideoInfo, width: int) -> VideoInfo:
    """Info describing frames decoded with decode_cmd(width=...)."""
    width = min(width, info.width) // 2 * 2
    height = max(2, int(round(info.height * width / info.width / 2)) * 2)
    clone = VideoInfo(**{k: getattr(info, k) for k in info.__dataclass_fields__ if k != "work_fmt"})
    clone.width, clone.height = width, height
    return clone


def read_frames(info: VideoInfo, start: float | None = None, count: int | None = None,
                width: int | None = None) -> tuple[list[Planes], VideoInfo]:
    """Decode a short run of frames (preview / analysis)."""
    out_info = scaled_info(info, width) if width and width < info.width else info
    cmd = decode_cmd(info, start, count, out_info.width if out_info is not info else None)
    res = subprocess.run(cmd, capture_output=True, timeout=180)
    if res.returncode != 0:
        raise MediaError(res.stderr.decode(errors="replace").strip()[-400:] or "decode failed")
    raw = res.stdout
    n = len(raw) // out_info.frame_bytes
    mv = memoryview(raw)
    frames = [split_planes(mv[i * out_info.frame_bytes:(i + 1) * out_info.frame_bytes], out_info) for i in range(n)]
    return frames, out_info


class Decoder:
    """Streaming decoder for full-file processing."""

    def __init__(self, info: VideoInfo):
        self.info = info
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(decode_cmd(info), stdout=subprocess.PIPE, stderr=self._err,
                                     bufsize=info.frame_bytes * 2)

    def read(self) -> Planes | None:
        assert self.proc.stdout is not None
        need = self.info.frame_bytes
        buf = bytearray(need)
        view = memoryview(buf)
        got = 0
        while got < need:
            n = self.proc.stdout.readinto(view[got:])
            if not n:
                break
            got += n
        if got < need:
            return None
        return split_planes(bytes(buf), self.info)

    def error_text(self) -> str:
        self._err.seek(0)
        return self._err.read().decode(errors="replace").strip()[-600:]

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        if self.proc.stdout:
            self.proc.stdout.close()
        rc = self.proc.returncode
        self._err.close()
        return rc


CODECS = {
    "prores": {"ext": ".mov", "label": "ProRes 422 HQ"},
    "h265": {"ext": ".mp4", "label": "H.265 10-bit"},
    "h264": {"ext": ".mp4", "label": "H.264 8-bit"},
    "ffv1": {"ext": ".mkv", "label": "FFV1 lossless (testing / archive)"},
}

_MP4_AUDIO_COPY = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}


def encode_cmd(info: VideoInfo, output: Path, codec: str) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-f", "rawvideo", "-pix_fmt", info.work_fmt, "-s", f"{info.width}x{info.height}",
           "-r", str(info.fps), *info.color_args(), "-i", "pipe:0",
           "-i", str(info.path),
           "-map", "0:v:0", "-map", "1:a:0?", "-map_metadata", "1"]
    if codec == "prores":
        out_fmt = "yuv422p10le"
        cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"]
    elif codec == "h265":
        out_fmt = "yuv420p10le"
        cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", "16",
                "-tag:v", "hvc1", "-x265-params", "log-level=error"]
    elif codec == "h264":
        out_fmt = "yuv420p"
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "15"]
    elif codec == "ffv1":
        out_fmt = info.work_fmt
        cmd += ["-c:v", "ffv1", "-level", "3", "-slices", "4"]
    else:
        raise MediaError(f"Unknown codec {codec}")
    # Range pinned in the same filter that converts the format, so nothing re-maps levels.
    rng = "full" if info.color_range == "pc" else "limited"
    # ProRes cannot signal full range: full-range sources are converted to limited for it.
    out_rng = "limited" if codec == "prores" else rng
    cmd += ["-vf", f"scale=in_range={rng}:out_range={out_rng},format={out_fmt}", "-pix_fmt", out_fmt]
    # Same tags on the output side so the encoder writes them into the bitstream/container.
    tags = info.color_args()
    if out_rng != rng:
        tags[1] = "tv"
    cmd += tags

    if info.audio_codec:
        if codec == "ffv1":
            cmd += ["-c:a", "copy"]
        elif codec == "prores":
            cmd += ["-c:a", "copy" if info.audio_codec.startswith("pcm_") or info.audio_codec in ("aac", "alac") else "pcm_s16le"]
        else:
            cmd += ["-c:a", "copy" if info.audio_codec in _MP4_AUDIO_COPY else "aac"]
            if info.audio_codec not in _MP4_AUDIO_COPY:
                cmd += ["-b:a", "256k"]
    if CODECS[codec]["ext"] == ".mp4":
        cmd += ["-movflags", "+faststart"]
    cmd += [str(output)]
    return cmd


class Encoder:
    def __init__(self, info: VideoInfo, output: Path, codec: str):
        self.info = info
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(encode_cmd(info, output, codec), stdin=subprocess.PIPE,
                                     stderr=self._err, bufsize=info.frame_bytes * 2)

    def write(self, planes: Planes):
        assert self.proc.stdin is not None
        self.proc.stdin.write(join_planes(planes, self.info))

    def finish(self) -> int:
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        return self.proc.wait()

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except BrokenPipeError:
            pass
        self.proc.wait()

    def error_text(self) -> str:
        self._err.seek(0)
        txt = self._err.read().decode(errors="replace").strip()[-600:]
        return txt

    def close(self):
        self._err.close()


# ---------------------------------------------------------------- display only

_MATRIX = {  # (Kr, Kb)
    "bt709": (0.2126, 0.0722), "bt470bg": (0.299, 0.114), "smpte170m": (0.299, 0.114),
    "bt2020nc": (0.2627, 0.0593), "bt2020c": (0.2627, 0.0593), "smpte240m": (0.212, 0.087),
}


def to_bgr8(p: Planes, info: VideoInfo, max_width: int | None = None):
    """YUV planes -> BGR uint8 for previews. Uses the source matrix and range."""
    import cv2
    scale = float(1 << (info.bits - 8))
    y = p.y.astype(np.float32) / scale
    h, w = y.shape
    u = cv2.resize(p.u.astype(np.float32) / scale, (w, h), interpolation=cv2.INTER_LINEAR)
    v = cv2.resize(p.v.astype(np.float32) / scale, (w, h), interpolation=cv2.INTER_LINEAR)
    if info.color_range == "pc":
        yn, un, vn = y / 255.0, (u - 128.0) / 255.0, (v - 128.0) / 255.0
    else:
        yn, un, vn = (y - 16.0) / 219.0, (u - 128.0) / 224.0, (v - 128.0) / 224.0
    kr, kb = _MATRIX.get(info.color_space, _MATRIX["bt709"])
    kg = 1.0 - kr - kb
    r = yn + 2.0 * (1.0 - kr) * vn
    b = yn + 2.0 * (1.0 - kb) * un
    g = (yn - kr * r - kb * b) / kg
    bgr = np.clip(np.dstack([b, g, r]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if max_width and w > max_width:
        nh = int(round(h * max_width / w))
        bgr = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
    return bgr
