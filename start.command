#!/bin/bash
# FPV Cleaner launcher (macOS: double-click). Also works from any bash shell.
cd "$(dirname "$0")"
PORT="${FPV_PORT:-8765}"
URL="http://127.0.0.1:$PORT"

pause_exit() { read -n 1 -s -r -p "Press any key to close"; echo; exit 1; }

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install it from python.org or with Homebrew: brew install python"; pause_exit
fi
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "FFmpeg is required. With Homebrew: brew install ffmpeg"; pause_exit
fi

# Already running? Just open it.
if curl -s -m 1 "$URL/api/health" | grep -q '"name":"FPV Cleaner"'; then
  echo "FPV Cleaner is already running at $URL"; open "$URL" 2>/dev/null || xdg-open "$URL"; exit 0
fi
if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is used by another program. Start with another port: FPV_PORT=8770 ./start.command"; pause_exit
fi

# (Re)install dependencies when requirements.txt changed.
HASH=$( (shasum requirements.txt 2>/dev/null || sha1sum requirements.txt) | cut -d' ' -f1)
if [ ! -x .venv/bin/python ] || [ "$(cat .venv/.req-hash 2>/dev/null)" != "$HASH" ]; then
  echo "Setting up Python environment (first start only)…"
  python3 -m venv .venv || pause_exit
  .venv/bin/python -m pip install --quiet --upgrade pip || pause_exit
  .venv/bin/pip install --quiet -r requirements.txt || pause_exit
  echo "$HASH" > .venv/.req-hash
fi

# Optional High-quality mode (PyTorch, ~300 MB). Asked once; run install-hq.command any time later.
if [ ! -f .venv/.hq-choice ]; then
  echo
  read -r -p "Install High-quality mode (AI models, PyTorch ~300 MB download)? [y/N] " HQ
  case "$HQ" in [yY]*) echo yes > .venv/.hq-choice ;; *) echo no > .venv/.hq-choice ;; esac
fi
if [ "$(cat .venv/.hq-choice)" = "yes" ] && ! .venv/bin/python -c "import torch" >/dev/null 2>&1; then
  FPV_NONINTERACTIVE=1 ./install-hq.command || echo "High quality stays disabled for now (Standard works)."
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1

FPV_PORT="$PORT" .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port "$PORT" --log-level warning &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT INT TERM

for _ in $(seq 1 60); do
  if curl -s -m 1 "$URL/api/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 $PID 2>/dev/null; then echo "Server failed to start."; pause_exit; fi
  sleep 0.25
done
echo "FPV Cleaner running at $URL. Close this window to stop it."
open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null
wait $PID
