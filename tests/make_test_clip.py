"""Synthetic FPV-style test clip: fast pan/yaw over texture, burned-in OSD,
digital-link chroma/luma breakup on random frames. Writes a clean ground truth
and a damaged version (both lossless FFV1) plus the damage masks.

    python tests/make_test_clip.py out_dir [--size 1280x720] [--frames 90]
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def texture(w, h, rng):
    base = np.zeros((h, w, 3), np.float32)
    for octave in range(5):
        s = 2 ** (octave + 2)
        n = rng.random((h // s + 2, w // s + 2, 3)).astype(np.float32)
        base += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) / (octave + 1)
    base = (base - base.min()) / (base.max() - base.min())
    img = (base * 200 + 20).astype(np.uint8)
    for _ in range(60):  # trees / gates / buildings
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(20, 160))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(10, 80)), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def osd(frame, i):
    h, w = frame.shape[:2]
    f = h / 720
    def text(t, x, y, col=(255, 255, 255)):
        cv2.putText(frame, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * f, (0, 0, 0), int(5 * f), cv2.LINE_AA)
        cv2.putText(frame, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * f, col, max(1, int(2 * f)), cv2.LINE_AA)
    text("16.4V  98%", int(30 * f), int(50 * f))
    text("RSSI -62  LQ 99", w - int(330 * f), int(50 * f))
    text("ALT 42m  DIST 310m", int(30 * f), h - int(30 * f))
    text("LOW BAT" if i % 40 < 20 else "", w // 2 - int(70 * f), h // 2 + int(140 * f), (60, 60, 255))
    cv2.line(frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (255, 255, 255), 2)


def damage(frame, rng):
    """Digital FPV breakup: macroblock rows with wrong chroma, smeared blocks."""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    for _ in range(int(rng.integers(2, 7))):
        bw, bh = 16 * int(rng.integers(2, 14)), 16 * int(rng.integers(1, 5))
        x, y = 16 * int(rng.integers(0, max(1, (w - bw) // 16))), 16 * int(rng.integers(0, max(1, (h - bh) // 16)))
        kind = rng.random()
        region = ycc[y:y + bh, x:x + bw]
        if kind < 0.45:      # chroma shift (green / magenta cast)
            region[..., 1] += int(rng.choice([-1, 1]) * rng.integers(25, 60))
            region[..., 2] += int(rng.choice([-1, 1]) * rng.integers(25, 60))
        elif kind < 0.8:     # flat wrong-colour block
            region[..., 1] = int(rng.integers(60, 200))
            region[..., 2] = int(rng.integers(60, 200))
        else:                # luma + chroma corruption (grey/pink smear)
            region[..., 0] = np.clip(region[..., 0] * 0.4 + int(rng.integers(60, 200)) * 0.6, 0, 255)
            region[..., 1] = 160
            region[..., 2] = 150
        mask[y:y + bh, x:x + bw] = 255
    out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return out, mask


def encode(frames, path, fps, extra):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "pipe:0", "-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames)/fps}",
           "-map", "0:v", "-map", "1:a", "-shortest"] + extra + [str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0, cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--objects", action="store_true", help="add fast independently moving objects")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    rng = np.random.default_rng(7)
    world = texture(w * 3, h * 3, rng)
    a.out.mkdir(parents=True, exist_ok=True)
    clean, bad, masks = [], [], []
    for i in range(a.frames):
        t = i / a.fps
        # Fast, varying FPV motion: pan + yaw-like rotation + slight zoom.
        cx = w * 1.5 + a.speed * (w * 0.5 * np.sin(t * 1.7) + 900 * t * (w / 1280))
        cy = h * 1.5 + a.speed * h * 0.3 * np.sin(t * 2.3)
        ang = a.speed * 12 * np.sin(t * 1.1)
        zoom = 1.0 + 0.08 * np.sin(t * 0.9)
        cx = (cx % (w * 2)) + w * 0.5
        M = cv2.getRotationMatrix2D((cx, cy), ang, zoom)
        M[0, 2] -= cx - w / 2
        M[1, 2] -= cy - h / 2
        f = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if a.objects:  # independently moving foreground (gate posts, other quads, branches)
            ox = int((i * 37) % (w + 200)) - 100
            cv2.circle(f, (ox, int(h * 0.55 + 80 * np.sin(i * 0.3))), int(h * 0.09), (40, 40, 230), -1)
            bx = w - int((i * 23) % (w + 300)) + 150
            cv2.rectangle(f, (bx, int(h * 0.2)), (bx + int(w * 0.04), h), (30, 200, 60), -1)
        osd(f, i)
        clean.append(f)
        if i % 5 == 2 or rng.random() < 0.08:
            d, m = damage(f, rng)
        else:
            d, m = f.copy(), np.zeros((h, w), np.uint8)
        bad.append(d)
        masks.append(m)
    lossless = ["-c:v", "ffv1", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "bt709", "-color_range", "tv", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                "-c:a", "pcm_s16le"]
    encode(clean, a.out / "clean.mkv", a.fps, lossless)
    encode(bad, a.out / "damaged.mkv", a.fps, lossless)
    np.save(a.out / "masks.npy", np.stack(masks))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
