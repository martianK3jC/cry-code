#!/usr/bin/env bash
# Run ON the Raspberry Pi from this folder:  bash setup_pi_venv.sh
# Recreates .venv if FORCE_NEW_VENV=1 is set.
set -euo pipefail

cd "$(cd "$(dirname "$0")" && pwd)"
ROOT="$PWD"
echo "PhilCry setup — directory: $ROOT"

need_apt=true
if ! command -v apt-get >/dev/null 2>&1; then
  need_apt=false
fi

if $need_apt && command -v sudo >/dev/null 2>&1; then
  echo "Installing system packages (sudo will ask for password)…"
  sudo apt-get update -qq
  sudo apt-get install -y \
    python3-venv python3-full build-essential python3-dev \
    swig liblgpio-dev libportaudio2 alsa-utils libasound2-plugins
else
  echo "Skipping apt (no apt-get or no sudo). Install missing deps manually if pip fails."
fi

if [[ "${FORCE_NEW_VENV:-0}" == "1" ]]; then
  echo "Removing old .venv (FORCE_NEW_VENV=1)…"
  rm -rf .venv
fi

if [[ ! -d .venv ]]; then
  echo "Creating virtual environment…"
  python3 -m venv .venv
fi

# shellcheck source=/dev/null
source .venv/bin/activate

echo "Python: $(which python)"
python -m pip install --upgrade pip
python -m pip install -r requirements_rpi5.txt

python -c "import sounddevice as sd; import numpy as np; import onnxruntime as ort; print('Imports OK:', sd.__version__, np.__version__, ort.__version__)"

echo ""
echo "Done. Start PhilCry with:"
echo "  cd \"$ROOT\" && source .venv/bin/activate && python main.py"
echo "  (default loads philcry_final.onnx when present). Phase 2 weights:"
echo "  python main.py --onnx philcry_phase2.onnx"
