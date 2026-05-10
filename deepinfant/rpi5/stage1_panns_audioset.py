"""
PhilCry — Stage-1 PANNs AudioSet ONNX gate (isolated).

This module only loads the sidecar ONNX, runs sigmoid tagging on **log-mel** built via
``waveform_to_classifier_spec_batch`` (same view as the 5-way classifier), and aggregates
scores. It does **not** import TFT/LCD/GPIO nor ``audio_capture`` — tweak Stage-1 ONNX here
without touching ``main.py`` listen/capture/UI wiring.

Exports:
    ``ensure_panns_audioset_gate_ready`` — startup ONNX check (called from ``cry_gate``).
    ``passes_panns_audioset_gate`` — returns ``(pass, aggregate_score)``.

CONFIG: ``stage1_panns_onnx_filename``, ``stage1_panns_export_indices`` (startup log / laptop
must export ONNX with the same indices in the same channel order).
"""

from __future__ import annotations

import os

import numpy as np
import onnxruntime as ort

from config import CONFIG
from inference import resolve_sidecar_onnx_path, waveform_to_panns_gate_spec_batch

# Kong et al. / PANNs fc_audioset row order for reference messages (startup log only).
_AUDIOSET_GATE_LABELS: dict[int, str] = {
    22: "Crying, sobbing",
    23: "Baby cry, infant cry",
}

_sess: ort.InferenceSession | None = None
_in_name: str | None = None


def reset_panns_session_for_tests() -> None:
    """Clear lazy session (unit tests only)."""
    global _sess, _in_name
    _sess = None
    _in_name = None


def _get_session() -> tuple[ort.InferenceSession, str]:
    global _sess, _in_name
    if _sess is None:
        name = str(CONFIG.get("stage1_panns_onnx_filename", "panns_stage1_baby_so_gate.onnx"))
        path = resolve_sidecar_onnx_path(name)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f'Stage1 PANNs gate ONNX not found ({path}). '
                f'Run on laptop: python export_panns_cry_gate.py and copy «{name}» next to main.py.'
            )
        _sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        ins = _sess.get_inputs()
        outs = _sess.get_outputs()
        if not ins or not outs:
            raise RuntimeError("PANNs gate ONNX has no inputs/outputs")
        _in_name = ins[0].name
    assert _sess is not None and _in_name
    return _sess, _in_name


def _indices_log_line() -> str:
    raw = CONFIG.get("stage1_panns_export_indices", (22, 23))
    if not isinstance(raw, (list, tuple)) or not raw:
        return "(see ONNX)"
    parts: list[str] = []
    for x in raw:
        i = int(x)
        label = _AUDIOSET_GATE_LABELS.get(i, "?")
        parts.append(f"{i}«{label}»")
    return " + ".join(parts)


def ensure_panns_audioset_gate_ready() -> None:
    """Load ONNX once when ``stage1_mode`` is ``panns_audioset``. Exits if missing when strict."""
    if not CONFIG.get("stage1_cry_detection_enabled", True):
        return
    mode = str(CONFIG.get("stage1_mode", "panns_audioset")).lower().strip()
    if mode != "panns_audioset":
        return

    name = str(CONFIG.get("stage1_panns_onnx_filename", "panns_stage1_baby_so_gate.onnx"))
    path = resolve_sidecar_onnx_path(name)
    strict = bool(CONFIG.get("stage1_panns_require_onnx", True))

    if not os.path.isfile(path):
        msg = (
            f'Stage 1 uses PANNs AudioSet but ONNX was not found.\n'
            f'  Tried: {path}\n'
            f'  Deploy «{os.path.basename(name)}» next to main.py (or copy from deepinfant/export/).\n'
            f'  Laptop: cd deepinfant/cnn14 && python export_panns_cry_gate.py\n'
            f'  Or set stage1_mode=«heuristic», or stage1_panns_require_onnx=False for dev fallback.'
        )
        if strict:
            raise SystemExit(msg)
        print(f"  WARNING:\n{msg}", flush=True)
        return

    try:
        _get_session()
    except Exception as e:
        if strict:
            raise SystemExit(f"Stage 1 PANNs gate failed to load ({path}): {e}") from e
        print(f"  WARNING: Stage 1 PANNs gate failed to load: {e}", flush=True)
        return

    agg = str(CONFIG.get("stage1_panns_aggregate", "max")).lower().strip()
    thresh = float(CONFIG.get("stage1_panns_min_prob", 0.38))
    print(
        f"  Stage 1: PANNs AudioSet gate OK — {_indices_log_line()} "
        f"→ aggregate={agg}; pass if ≥ {thresh:.2f} before 5-way cry classes.",
        flush=True,
    )


def passes_panns_audioset_gate(waveform: np.ndarray) -> tuple[bool, float]:
    """
    ONNX sigmoid tags for exported AudioSet indices; aggregate max or mean (CONFIG).
    Uses the **same** log-mel path as ``DeepInfantInference``.
    """
    spec_batch = waveform_to_panns_gate_spec_batch(waveform)
    if spec_batch is None:
        return False, 0.0

    sess, in_name = _get_session()
    raw = sess.run(None, {in_name: spec_batch})[0]
    probs = np.asarray(raw, dtype=np.float64).reshape(-1)
    if probs.size == 0:
        return False, 0.0

    agg = str(CONFIG.get("stage1_panns_aggregate", "max")).lower().strip()
    if agg == "mean":
        score = float(np.mean(probs))
    else:
        score = float(np.max(probs))

    thresh = float(CONFIG.get("stage1_panns_min_prob", 0.38))
    return score >= thresh, score
