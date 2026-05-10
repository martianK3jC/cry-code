#!/usr/bin/env bash
# PhilCry — full laptop stack: preprocess → rebuild Filipino manifest → dataset →
# SMOTE → train (3 phases) → evaluate → domain/age JSON → ONNX export (via run_pipeline.py).
#
# Usage (from repo root deepinfant/):
#   ./scripts/run_full_stack.sh
#   ./scripts/run_full_stack.sh -- [args forwarded to evaluate_domain_age.py]
#
# Prereqs: Python env with requirements_laptop.txt (torch, librosa, etc.).
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Prefer PHILCRY_PYTHON, then active venv, then .venv only if it runs on this CPU.
# Copied/wrong-arch venvs fail with: cannot execute binary file: Exec format error
_pick_py() {
  if [[ -n "${PHILCRY_PYTHON:-}" ]]; then
    echo "$PHILCRY_PYTHON"
    return
  fi
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    echo "python"
    return
  fi
  local cand="$ROOT/.venv/bin/python"
  if [[ -x "$cand" ]] && "$cand" -c "import sys" 2>/dev/null; then
    echo "$cand"
    return
  fi
  if [[ -f "$cand" ]]; then
    echo "WARN: .venv/python is present but cannot run here (wrong architecture or copied venv)." >&2
    echo "WARN: Fix: cd \"$ROOT\" && rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements_laptop.txt" >&2
  fi
  command -v python3 >/dev/null 2>&1 && echo "python3" && return
  echo "python"
}

PYBIN="$(_pick_py)"
PY=("$PYBIN")

echo "==> Pipeline Python: ${PY[*]}"
"${PY[@]}" run_pipeline.py "$@"

echo "==> Done (training pipeline + export). ONNX and related artifacts: export/ and rpi5/"
