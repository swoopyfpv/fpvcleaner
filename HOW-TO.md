# How to use FPV Cleaner

A practical guide from install to finished clip. For what every setting does internally, see [README.md](README.md).

---

## 1. Install (once)

You need a Mac with **Python 3** and **FFmpeg**.

```bash
# FFmpeg (and Python, if missing) via Homebrew
brew install ffmpeg python

# Get the app
git clone https://github.com/swoopyfpv/fpvcleaner.git
cd fpvcleaner
```

Then double-click **`start.command`** in Finder.

- The first start creates a local Python environment (`.venv`) and installs the dependencies. That takes a minute or two.
- It asks once whether to install **High quality** mode (AI models, about 300 MB download). Answer `n` if unsure; you can add it later (see section 6).
- Your browser opens **http://127.0.0.1:8765**. Keep the Terminal window open while you work; closing it stops the app.

> **Downloaded as ZIP instead of `git clone`?** macOS may block the double-click. Right-click `start.command` → **Open** → **Open**. If it says "permission denied", run `chmod +x start.command install-hq.command` in the folder once.

Everything runs locally. Your footage never leaves your computer.

---

## 2. Open a clip

Two ways:

| | How | Where the result goes |
|---|---|---|
| **Paste a path** (recommended) | In Finder, right-click the file, hold **⌥ Option**, choose **Copy "…" as Pathname**, paste it into the field and click **Open**. | Next to the original, as `name_cleaned.mov` |
| **Drop the file** | Drag it onto the drop area. | The app copies it first, which takes time for big files. Download the result from the app afterwards. |

As soon as the clip is open, a **scan** of the whole clip runs in the background (its progress shows next to the file name). After that, the **timeline** under the preview shows every damaged frame:

- **orange** = damaged (lines, sparkle, colour errors)
- **red** = broken (washout, signal loss)

---

## 3. Pick the mode

At the top of the right-hand panel:

- **Analog**: analog goggles/DVR (sparkle, colour lines, white flashes, colour flicker, diagonal stripes).
- **Digital**: DJI, Walksnail, HDZero (wrong-colour blocks and colour casts from link breakup).

The app remembers the mode you used last.

---

## 4. Check and tune

1. **Jump to damage**: click an orange/red bar in the timeline, use **damage ◀ / ▶**, or press **n** (next) / **p** (previous).
2. **Compare**: drag the white divider in the preview. Original on the left, cleaned on the right.
3. **Step frames** with **← / →** (hold **Shift** for 10 frames).
4. **See what changes** with the **View** menu:
   - *Repair mask overlay*: highlights what gets repaired.
   - *Difference*: everything that changed, amplified.
   - *Rebuilt from neighbours*: what the app would use to rebuild a broken frame.
   - *OSD / static layer*: what is protected as OSD or prop guard.

With **Live preview** on, every slider change updates the preview automatically.

### Starting points (Analog)

The defaults work for most footage. Adjust only if needed:

| You see… | Try |
|---|---|
| Damage left untouched | **Damage sensitivity** up (60–70 %) |
| Clean frames being changed | **Damage sensitivity** down (30–40 %) |
| Colour hue jumping (trees green/pink, purple sky) | **Colour/brightness flicker** up (90–100 %) |
| Picture looks too smooth/soft | **Grain reduction** and **Colour noise** down |
| Too much grain left | **Grain reduction** up, or **Quality: High** |
| Diagonal moiré lines | **Interference stripes** up (only works if the scan found stripes; the hint under the slider says so) |
| Long dropouts not bridged | **Search range** up (8–10 frames) |

**reset** (next to "Mode") restores all defaults.

---

## 5. Process

1. Choose the **Codec**:
   - **ProRes 422 HQ**: for editing and grading in Resolve or Final Cut (large files).
   - **H.265 10-bit**: small files, keeps 10-bit.
   - **H.264**: plays everywhere.
   - **FFV1**: lossless archive (not supported by Resolve).
2. Leave **Save next to the original** on (only shown when you opened by path).
3. Click **Process video**. Progress shows fps and time left. **cancel** is safe; no half-written file is left behind.
4. When done: **Show in Finder** or **Download**.

Audio is kept, and colour tags are carried over, so the clip grades the same as the original.

---

## 6. High quality mode (optional)

In Analog mode, **Quality → High** uses two AI models:

- **RIFE** rebuilds lost frames and bands more cleanly on fast motion.
- **FastDVDnet** removes far more grain (picture gets a little softer).

It is noticeably slower than Standard. On Apple Silicon it runs on the GPU.

**Install later:** double-click **`install-hq.command`**, then restart the app. If PyTorch isn't available for your Python, the installer fetches a matching Python 3.12 by itself. If it still fails, copy the text from its window; the system info at the top shows the cause.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| "FFmpeg is required" | `brew install ffmpeg`, then start again |
| "Port 8765 is used by another program" | Start with another port: `FPV_PORT=8770 ./start.command` |
| Browser shows nothing | The app may still be starting; reload after a few seconds. Check the Terminal window for errors. |
| "High quality not installed yet" | Run `install-hq.command` (section 6) |
| After an update, something behaves oddly | Delete the `.venv` folder and start again; it rebuilds itself |

**Update to a new version:**

```bash
cd fpvcleaner
git pull
```

Then start as usual. Dependencies are reinstalled automatically when they changed.

---

## Good to know

- **Clean frames stay untouched.** With all filters off, the output is bit-identical to the source.
- **Short damage** (one or a few frames) repairs best. If a dropout lasts many frames in a row, there is no clean picture to rebuild from; the app reduces the damage but can't recover detail that was never transmitted.
- **Uploaded copies** in `work/uploads` are deleted after 24 hours or when you close the file.
