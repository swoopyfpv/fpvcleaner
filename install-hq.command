#!/bin/bash
# Installs the optional High-quality mode (PyTorch). Double-click, or run from Terminal.
# If PyTorch has no build for the Python in use, a matching Python 3.12 is fetched
# automatically (via uv) and the app's environment is rebuilt with it.
cd "$(dirname "$0")"
set -u

pause_exit() { [ "${FPV_NONINTERACTIVE:-}" = "1" ] || read -n 1 -s -r -p "Press any key to close"; echo; exit "${1:-1}"; }
say() { printf '%s\n' "$*"; }

OS=$(uname -s)
HW=$(uname -m)
if [ "$OS" = "Darwin" ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then HW=arm64; fi
MACOS=$( [ "$OS" = "Darwin" ] && sw_vers -productVersion 2>/dev/null || echo "-")

if [ ! -x .venv/bin/python ]; then
  say "Start the app once with start.command first (it sets up the environment)."; pause_exit 1
fi
PYV=$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
PYARCH=$(.venv/bin/python -c 'import platform; print(platform.machine())')

say "FPV Cleaner, High-quality mode setup"
say "  System:  $OS $MACOS, CPU $HW"
say "  Python:  $PYV ($PYARCH)"
[ "$HW" = "arm64" ] && [ "$PYARCH" = "x86_64" ] && \
  say "  Note:    this Python is an Intel build running under Rosetta, so no Apple GPU support."
say

torch_ok() { "$1" -c "import torch, numpy; torch.zeros(1).numpy()" >/dev/null 2>&1; }

if torch_ok .venv/bin/python; then
  say "PyTorch is already installed."; echo yes > .venv/.hq-choice; pause_exit 0
fi

# 1) Plain install into the current environment (works on Apple Silicon with Python 3.10–3.14).
if [ -z "${FPV_FORCE_FALLBACK:-}" ] && { [ "$PYARCH" = "arm64" ] || [ "$PYARCH" = "aarch64" ] || [ "$OS" != "Darwin" ]; }; then
  say "Installing PyTorch…"
  if .venv/bin/python -m pip install --quiet -r requirements-hq.txt && torch_ok .venv/bin/python; then
    echo yes > .venv/.hq-choice; say "Done. Restart start.command to use High quality."; pause_exit 0
  fi
  say "No PyTorch build for Python $PYV on this system. Trying with Python 3.12 instead…"
fi

# 2) Rebuild the environment with a Python that PyTorch supports.
if [ "$OS" = "Darwin" ]; then
  if [ "$HW" = "arm64" ]; then PYREQ="cpython-3.12-macos-aarch64"; EXTRA="requirements-hq.txt"
  else PYREQ="cpython-3.12-macos-x86_64"; EXTRA="requirements-hq-intel.txt"
    say "Intel Mac: PyTorch is only available up to version 2.2.2 here (runs on the CPU)."
  fi
else
  PYREQ="3.12"; EXTRA="requirements-hq.txt"
fi

say "Getting uv (fetches a matching Python without Homebrew)…"
.venv/bin/python -m pip install --quiet uv || { say "Could not install uv."; pause_exit 1; }
UV=.venv/bin/uv
[ -x "$UV" ] || UV="$(.venv/bin/python -c 'import uv, os; print(uv.find_uv_bin())' 2>/dev/null)"
[ -x "$UV" ] || { say "uv not found after install."; pause_exit 1; }

rm -rf .venv-new
say "Setting up Python 3.12 ($PYREQ)…"
"$UV" venv --quiet --seed --python "$PYREQ" .venv-new || { say "Could not get Python 3.12."; rm -rf .venv-new; pause_exit 1; }
say "Installing app requirements and PyTorch (this downloads a few hundred MB)…"
if "$UV" pip install --quiet --python .venv-new/bin/python -r requirements.txt -r "$EXTRA" && torch_ok .venv-new/bin/python; then
  HASH=$( (shasum requirements.txt 2>/dev/null || sha1sum requirements.txt) | cut -d' ' -f1)
  rm -rf .venv-old && mv .venv .venv-old && mv .venv-new .venv && rm -rf .venv-old
  echo "$HASH" > .venv/.req-hash
  echo yes > .venv/.hq-choice
  say; say "Done: $(.venv/bin/python -c 'import torch, platform; print("PyTorch", torch.__version__, "on Python", platform.python_version())')"
  say "Restart start.command to use High quality."
  pause_exit 0
fi
rm -rf .venv-new
say
say "PyTorch could not be installed. The app keeps working in Standard quality."
say "Please send this window's text so the cause can be fixed."
pause_exit 1
