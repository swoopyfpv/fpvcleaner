"""Score a repaired clip against the synthetic ground truth.

    python tests/evaluate.py clip_dir repaired_file
"""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.media import probe, read_frames


def load(p):
    info = probe(Path(p))
    frames, _ = read_frames(info)
    return info, frames


def main():
    d = Path(sys.argv[1]); out = Path(sys.argv[2])
    ci, clean = load(d / "clean.mkv")
    _, bad = load(d / "damaged.mkv")
    oi, fixed = load(out)
    masks = np.load(d / "masks.npy")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_test_clip import osd as draw_osd
    osd_err = []
    n = min(len(clean), len(bad), len(fixed))
    cw, ch = ci.chroma_size
    e_bad, e_fix, e_ok_bad, e_ok_fix, exact, y_bad, y_fix = [], [], [], [], [], [], []
    for i in range(n):
        m = cv2.resize(masks[i], (cw, ch), interpolation=cv2.INTER_AREA) > 127
        def cerr(a):
            return np.hypot(a.u.astype(np.float32) - clean[i].u, a.v.astype(np.float32) - clean[i].v)
        eb, ef = cerr(bad[i]), cerr(fixed[i])
        if m.any():
            e_bad.append(eb[m].mean()); e_fix.append(ef[m].mean())
            my = masks[i] > 127
            y_bad.append(np.abs(bad[i].y.astype(np.float32) - clean[i].y)[my].mean())
            y_fix.append(np.abs(fixed[i].y.astype(np.float32) - clean[i].y)[my].mean())
        ok = ~cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        e_ok_bad.append(eb[ok].mean()); e_ok_fix.append(ef[ok].mean())
        canvas = np.zeros((ci.height, ci.width, 3), np.uint8); draw_osd(canvas, i)
        om = cv2.resize((canvas.max(2) > 0).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool) & ok
        osd_err.append(np.hypot(fixed[i].u.astype(np.float32) - bad[i].u, fixed[i].v.astype(np.float32) - bad[i].v)[om].mean())
        exact.append(np.mean((fixed[i].u == bad[i].u)[ok] & (fixed[i].v == bad[i].v)[ok]))
    print(f"frames compared        : {n} (out {len(fixed)}, src {len(bad)})")
    print(f"damaged-area chroma err: {np.mean(e_bad):6.2f} -> {np.mean(e_fix):6.2f}  "
          f"({100*(1-np.mean(e_fix)/np.mean(e_bad)):.1f}% removed)")
    print(f"damaged-area luma err  : {np.mean(y_bad):6.2f} -> {np.mean(y_fix):6.2f}")
    print(f"clean-area chroma err  : {np.mean(e_ok_bad):6.3f} -> {np.mean(e_ok_fix):6.3f}  (should stay ~0)")
    print(f"OSD chroma change      : {np.mean(osd_err):6.3f}  (should stay ~0)")
    print(f"clean-area untouched   : {100*np.mean(exact):.3f}% of chroma pixels bit-exact")

if __name__ == "__main__":
    main()
