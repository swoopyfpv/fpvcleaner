# FPV Cleaner V4.5

Cleans FPV DVR footage locally in your browser (Python/OpenCV/FFmpeg). Footage never leaves your computer. Two modes:

- **Analog**: repairs colour lines and sparkle rows, corrects washed-out frames and bands in place, rebuilds only frames whose picture is truly lost, corrects colour/brightness flicker, removes the diagonal interference stripes and reduces grain.
- **Digital**: repairs wrong-colour blocks and casts from digital link breakup (DJI, Walksnail, HDZero).

**New here? Read [HOW-TO.md](HOW-TO.md)** for a step-by-step guide.

## Start (macOS)

1. Install FFmpeg: `brew install ffmpeg` (Python 3 is needed too).
2. `git clone https://github.com/swoopyfpv/fpvcleaner.git`, then double-click `start.command`. The first start sets up a local `.venv`.
3. The app opens at `http://127.0.0.1:8765`. Closing the Terminal window stops it.

Other port: `FPV_PORT=8770 ./start.command`. Manual start:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

## Workflow

1. **Open** a clip: paste its path (recommended: no copy, result is saved next to the original) or drop it in (copied into `work/uploads`, deleted after 24 h or on close).
2. The clip is **scanned automatically** in the background: the timeline shows every damaged frame (orange) and broken frame (red). Click a bar, use **damage ◀ / ▶**, or press **n / p** to jump between damaged frames.
3. **Tune** on a damaged frame. ← / → step one frame (Shift: 10). The views **Repair mask overlay**, **Difference** and **Rebuilt from neighbours** show exactly what changes.
4. **Process**. Progress shows fps and time left; cancel is safe (no half-written file is left behind).

## Quality: Standard or High (AI)

In Analog mode, **Quality** switches between two engines:

- **Standard**: classical image processing only (optical flow, statistics, filters). Fast.
- **High**: two neural networks for the parts where they clearly do better:
  - **RIFE** (learned frame interpolation) rebuilds lost frames and lost bands from the nearest good frames. Fewer torn edges and double contours on fast motion.
  - **FastDVDnet** (learned video denoising, 5-frame window) replaces the classical grain reduction. Removes far more grain and colour speckle; slightly softer picture. The *Grain reduction* slider sets its strength. OSD text is kept crisp.

  Damage detection and the decision what to repair stay the same as in Standard.

**Install:** double-click `install-hq.command` (or answer "y" when `start.command` asks on first start). It installs PyTorch (a few hundred MB). If PyTorch has no build for your Python, it automatically fetches a matching Python 3.12 (via `uv`, no Homebrew needed) and rebuilds the app's environment with it:

| Mac | What gets installed |
|---|---|
| Apple Silicon, macOS 14+, Python 3.10–3.14 | Current PyTorch into the existing environment, runs on the Apple GPU |
| Apple Silicon with a newer Python, or Python running under Rosetta | Native Python 3.12 + PyTorch, runs on the Apple GPU |
| Intel Mac | Python 3.12 + PyTorch 2.2.2 (the last version with Intel-Mac builds), runs on the CPU |

Model weights are included in `models/` (MIT licensed, see `models/LICENSES.md`).

**Speed:** runs on the Apple GPU (Metal) on Apple Silicon Macs, otherwise on the CPU. On a 2-core CPU, High quality ran at about 0.7 fps for 480p (Standard: ~5 fps). The Apple GPU is expected to be several times faster, but this has not been measured yet. If an operation isn't supported on the GPU, the app switches to the CPU automatically.

## Analog mode

| Setting | Default | What it does |
|---|---|---|
| Fix washouts and signal loss | on | Washed-out frames/bands keep their own picture and get brightness, contrast and colour matched to the neighbouring frames. Only frames whose picture is gone (blown white, noise, OSD wiped) are rebuilt from neighbours. |
| Repair lines and bands | on | Thin colour lines and sparkle rows are filled from the clean rows above and below in the same frame. Lost bands at the top/bottom are taken from the neighbours, brightness-matched. |
| Damage sensitivity | 50 % | Higher flags milder damage (more frames rebuilt). |
| Grain reduction | 40 % | Temporal noise reduction toward the rebuilt estimate wherever it agrees with the frame. |
| Colour noise | 30 % | Extra smoothing of chroma speckle. |
| Colour/brightness flicker | 80 % | Corrects short colour-phase errors (e.g. orange trees turning green or pink), colour bands and brightness pumping. Keeps every pixel's detail; only colour and brightness are mapped back onto what the neighbouring frames (±0.1 s) agree on. |
| Interference stripes | 80 % | Notch filter for the diagonal moiré lines of analog video. Only active when the scan detects them. |
| Search range | ±6 frames | How far to look for good frames around a broken one. |
| Protect OSD | on | OSD and prop guards are taken from the screen, not motion-warped, so text stays crisp. |

How it works: a scan pass scores every frame's consistency with its neighbours (exposure changes and glare don't count as damage) and its colour sparkle (scene texture like roof tiles or foliage doesn't count), against the clip-wide normal level, so long damaged stretches are recognised as damaged too. It also learns the screen-static layer (OSD, prop guards) and the stripe frequency. Damaged frames are never used as references. Before the repair, a deflicker stage aligns the neighbouring frames (±0.1 s) to each frame and fits a local colour model (2×2 chroma matrix for hue/saturation/tint, gain/offset for brightness, plus a row-band pass for thin colour bands). The frame keeps its own detail; only colour and brightness are corrected, and only where the correction is clearly larger than estimation noise. Each frame is then examined row band by row band, because analog damage runs along scan lines:

- **brightness lifts** (a stretch of scan lines lifted or dimmed across the width) are levelled to match the rows around them;
- **colour-only bands** keep the frame's own brightness; only the colour is replaced;
- **sharpness**: repairs take their detail from one sharp neighbouring frame (not an average of two, which softens on fast motion); grain reduction is a temporal median of three sharp frames; clean frames stay practically untouched;
- **sparkle pixels** are removed within the frame itself (median of the neighbourhood, only on the outlier pixels), which also works inside long dropouts without clean neighbours;
- **damage must differ from both neighbours**: thin real objects (wires, guard edges) that one neighbour shows aren't mistaken for damage;
- **structure check**: content from neighbouring frames is only used where it structurally matches the frame (local correlation). On very fast motion, where interpolation fails, the frame keeps its own picture instead of getting stripes or misplaced patches;
- **thin lines** (colour lines, sparkle rows) are filled from the rows directly above and below, so no motion or timing comes from other frames;
- **washed-out bands or frames** are corrected in place (region-wise levels/colour match to the neighbour estimate), keeping the frame's own motion;
- **lost bands** (blown white or pure noise) are replaced from the neighbour frames, brightness-matched;
- **whole frames** are replaced only on real signal loss (most rows lost, or the OSD wiped together with the picture).

## Digital mode settings

| Setting | Default | What it does |
|---|---|---|
| Sensitivity | 60 % | Lower = only blatant colour errors. Higher = also faint casts. |
| Mix | 100 % | How much of the reconstruction replaces detected damage. |
| Temporal radius | 2 | Frames on each side used as references. 3–4 helps with breakup spanning several frames, costs speed. |
| Alignment tolerance | 50 % | How much warp residual still counts as "aligned". Lower is safer around fast objects. |
| Optical flow | Balanced | Fast / Balanced / High / Full. Balanced is fine for 1080p; use High for 4K detail. |
| Luma breakup mode | off | Also repairs grey/pink blocks whose brightness is broken. More coverage, but can occasionally repaint fast, flat-coloured objects. Check the overlay. |
| Protect OSD | on | Keeps burned-in goggle OSD from being ghosted. |

## Digital mode: how it works

- **Decoding/encoding via FFmpeg** in the source's own bit depth and chroma format (e.g. 10-bit 4:2:0 from DJI O3/O4). No RGB round trip, no colour-matrix conversion; untouched pixels stay bit-exact. Colour tags (primaries, transfer incl. D-Log M / HLG, matrix, range) are copied to the output.
- **Timing**: variable-frame-rate DVR files are normalised to constant frame rate so audio stays in sync. Audio is copied where the container allows.
- **Alignment**: DIS optical flow from the current frame to each neighbour. Each warped neighbour is weighted by its luma residual, so occlusions and bad flow are rejected locally.
- **Consensus**: robust median + reweighting of the aligned neighbours. Past *and* future frames must both back the reconstruction. That separates one-frame damage from real motion (occlusion, disocclusion).
- **Repair**: chroma is compared to the consensus at native chroma resolution; detected outliers are blended in. Luma (optional) is only touched where chroma also flags damage.
- **OSD protection**: pixels that stay fixed on screen while the scene moves are recognised as overlay, plus a bright-glyph fallback for still shots, with a few frames of temporal memory.
- **Speed**: decoder, encoder and several repair workers run in parallel. Results are identical to single-threaded processing.

## Output codecs

| Codec | Use |
|---|---|
| ProRes 422 HQ (.mov) | Editing/grading (Resolve, FCP). Large. |
| H.265 10-bit (.mp4) | Delivery or archive at small size, keeps 10-bit. |
| H.264 8-bit (.mp4) | Maximum compatibility. |
| FFV1 (.mkv) | Lossless archive/testing. Not supported by Resolve. |

## Tests

```bash
python tests/make_test_clip.py /tmp/fpv --objects          # synthetic clip with known damage
python tests/run_process.py /tmp/fpv/damaged.mkv /tmp/fpv/out.mkv ffv1
python tests/evaluate.py /tmp/fpv /tmp/fpv/out.mkv          # error removed vs ground truth
```

Null test on your own footage: process with Mix 0 % to FFV1. The result must be identical to the source.

## Limits

- Dropouts lasting many frames (e.g. 6+ in a row) can only be bridged from far-apart neighbours; fast motion then shows warping in the rebuilt frames.
- One-frame or short damage repairs best. Breakup lasting longer than the temporal radius cannot be reconstructed from neighbours.
- Scene cuts and the first/last frames have references on one side only and are repaired more conservatively.
- Frame-rate normalisation of VFR files can duplicate/drop single frames to keep sync (as NLEs do).

## Credits

High-quality mode includes two third-party models (code and weights, MIT licensed; full licence texts in [models/LICENSES.md](models/LICENSES.md)):

- **RIFE**: Zhewei Huang, Tianyuan Zhang, Wen Heng, Boxin Shi, Shuchang Zhou. *Real-Time Intermediate Flow Estimation for Video Frame Interpolation.* ECCV 2022. [github.com/hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE). Model files packaged by HolyWu in [vs-rife](https://github.com/HolyWu/vs-rife).
- **FastDVDnet**: Matias Tassano, Julie Delon, Thomas Veit. *FastDVDnet: Towards Real-Time Deep Video Denoising Without Flow Estimation.* CVPR 2020. [github.com/m-tassano/fastdvdnet](https://github.com/m-tassano/fastdvdnet)

Built on [FFmpeg](https://ffmpeg.org), [OpenCV](https://opencv.org) (incl. DIS optical flow), [NumPy](https://numpy.org), [FastAPI](https://fastapi.tiangolo.com) and, optionally, [PyTorch](https://pytorch.org). These are installed separately and not included in this repository.

The intermediate-flow approximation in the Standard rebuild follows the idea from *Super SloMo* (Jiang et al., CVPR 2018); no code was taken from it.

```bibtex
@inproceedings{huang2022rife,
  title={Real-Time Intermediate Flow Estimation for Video Frame Interpolation},
  author={Huang, Zhewei and Zhang, Tianyuan and Heng, Wen and Shi, Boxin and Zhou, Shuchang},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  year={2022}
}
@inproceedings{tassano2020fastdvdnet,
  title={FastDVDnet: Towards Real-Time Deep Video Denoising Without Flow Estimation},
  author={Tassano, Matias and Delon, Julie and Veit, Thomas},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2020}
}
```
