#!/usr/bin/env bash
# Lenovo Legion 5 (NVIDIA GPU) — Linux: training env for PhilCry / deepinfant
# Usage: from deepinfant/ run: bash scripts/setup_legion5_training.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
if ! command -v "$PY" &>/dev/null; then
  echo "Need python3 on PATH (or set PYTHON=/path/to/python3.12)."
  exit 1
fi

# Match project note: Python 3.12 avoids missing torch wheels on 3.14+
"$PY" -c "import sys; v=sys.version_info; sys.exit(0 if v.major==3 and v.minor==12 else 1)" 2>/dev/null || {
  echo "Warning: Prefer Python 3.12 for this repo. Found: $($PY --version)"
}

VENVDIR="${VENVDIR:-.venv312}"
if [[ ! -d "$VENVDIR" ]]; then
  "$PY" -m venv "$VENVDIR"
fi
# shellcheck source=/dev/null
source "$VENVDIR/bin/activate"
python -m pip install -U pip wheel

# PyTorch CUDA build (Legion discrete NVIDIA). Wheel index pinned to cu124; see https://pytorch.org/get-started/locally/
# if torch.cuda.is_available() is False, pick another CUDA line from that page for your driver.
TORCH_IDX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
echo "Installing torch/torchaudio from: $TORCH_IDX"
pip install torch torchaudio --index-url "$TORCH_IDX"

pip install -r requirements_laptop_no_torch.txt

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

echo ""
echo "Next: cd cnn14 && python train.py --phase 3"
echo "Ensure you copied checkpoints/, data/, and background_noise/ from your old laptop."
