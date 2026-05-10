"""
PhilCry — Stage 1 cry gate (RPi5)
Decides whether to run the 5-way ONNX classifier on the 5 s window.

Modes (CONFIG ``stage1_mode``):
- ``heuristic``: RMS / band-energy / dynamic-range cues (legacy).
- ``panns_audioset``: PANNs Cnn14 **AudioSet** head via ``stage1_panns_audioset.py``
  (sigmoid on exported indices — default laptop export: **22** *Crying, sobbing* +
  **23** *Baby cry, infant cry*). ONNX from ``cnn14/export_panns_cry_gate.py``.

Heuristic fallback defaults **off** (see ``stage1_panns_fallback_to_heuristic``).

This file keeps heuristic logic only; PANNs session/load/score lives in ``stage1_panns_audioset.py``
so TFT/mic/ALSA wiring in ``main.py`` stays untouched when you change Stage 1.

This is not clinical validation; tune thresholds on your mic + room.
"""

from __future__ import annotations

import os

import numpy as np
import librosa

from config import CONFIG
from inference import resolve_sidecar_onnx_path

from stage1_panns_audioset import (
    ensure_panns_audioset_gate_ready as ensure_stage1_panns_gate_ready,
    passes_panns_audioset_gate,
)

_panns_fallback_logged = False


def _frame_rms(y: np.ndarray, sr: int, frame_ms: float, hop_ms: float) -> np.ndarray:
    fl = max(1, int(sr * frame_ms / 1000.0))
    hop = max(1, int(sr * hop_ms / 1000.0))
    if len(y) < fl:
        return np.array([np.sqrt(np.mean(y**2)) + 1e-10], dtype=np.float64)
    out = []
    for i in range(0, len(y) - fl + 1, hop):
        out.append(np.sqrt(np.mean(y[i : i + fl] ** 2)))
    return np.array(out, dtype=np.float64) + 1e-10


def _band_energy_ratio(y: np.ndarray, sr: int, f_lo: float, f_hi: float) -> float:
    y = y.astype(np.float64)
    w = y * np.hanning(len(y))
    mag = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    m = (freqs >= f_lo) & (freqs <= f_hi)
    num = float(mag[m].sum())
    den = float(mag.sum()) + 1e-10
    return num / den


def passes_cry_gate_heuristic(waveform: np.ndarray) -> tuple[bool, float]:
    """Legacy spectral/RMS gate — ``passes_cry_gate`` when ``stage1_mode='heuristic'``."""
    sr = int(CONFIG["sample_rate"])
    y = np.asarray(waveform, dtype=np.float32).flatten()

    min_peak = float(CONFIG.get("stage1_min_peak_abs", 0.0))
    if min_peak > 0.0:
        peak_abs = float(np.max(np.abs(y)))
        if peak_abs < min_peak:
            lik = float(np.clip(peak_abs / min_peak if min_peak else 0.0, 0.0, 0.35))
            return False, lik

    top_db = float(CONFIG.get("stage1_trim_top_db", 48))
    y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trim) < 16:
        return False, 0.0

    min_trim_rms = float(CONFIG.get("stage1_min_trimmed_rms", 0.0))
    if min_trim_rms > 0.0:
        trim_rms = float(np.sqrt(np.mean(np.square(y_trim.astype(np.float64)))))
        if trim_rms < min_trim_rms:
            lik = float(np.clip(trim_rms / min_trim_rms, 0.0, 0.35))
            return False, lik

    min_sec = float(CONFIG.get("stage1_min_voiced_seconds", 0.35))
    voiced_s = len(y_trim) / sr
    if voiced_s < min_sec:
        return False, 0.0

    frame_ms = float(CONFIG.get("stage1_frame_ms", 30))
    hop_ms = float(CONFIG.get("stage1_frame_hop_ms", 10))
    rms = _frame_rms(y_trim, sr, frame_ms, hop_ms)
    med = float(np.median(rms))
    p95 = float(np.percentile(rms, 95))
    db_range = 20.0 * np.log10((p95 + 1e-10) / (med + 1e-10))
    min_db = float(CONFIG.get("stage1_min_dynamic_range_db", 10.0))

    flo, fhi = CONFIG.get("stage1_cry_band_hz", (250, 2200))
    ratio = _band_energy_ratio(y_trim, sr, float(flo), float(fhi))
    min_ratio = float(CONFIG.get("stage1_min_band_energy_ratio", 0.22))

    dyn_score = float(np.clip((db_range - 4.0) / 18.0, 0.0, 1.0))
    band_score = float(np.clip((ratio - 0.10) / 0.35, 0.0, 1.0))
    dur_score = float(np.clip((voiced_s - min_sec) / (2.0 * min_sec), 0.0, 1.0))
    cry_likeness = (dyn_score + band_score + dur_score) / 3.0

    strict = db_range >= min_db and ratio >= min_ratio

    alt_ratio = float(CONFIG.get("stage1_alt_pass_min_band_ratio", 0.30))
    alt_rms = float(CONFIG.get("stage1_alt_pass_min_rms", 0.035))
    total_rms = float(np.sqrt(np.mean(np.square(y_trim))))
    alt = ratio >= alt_ratio and total_rms >= alt_rms

    ok = strict or alt

    min_like_pass = float(CONFIG.get("stage1_min_cry_likeness_to_pass", 0.0))
    if ok and min_like_pass > 0.0 and cry_likeness < min_like_pass:
        return False, float(cry_likeness)

    return bool(ok), float(cry_likeness)


def passes_cry_gate(waveform: np.ndarray) -> tuple[bool, float]:
    """
    Stage-1 gate: should we run the 5-class ONNX model?

    Returns:
        (pass_stage2, cry_likeness) — ``cry_likeness`` is [0,1] heuristic score **or**
        PANNs aggregate sigmoid (interpret as tagging confidence, not calibrated probability).
    """
    global _panns_fallback_logged

    if not CONFIG.get("stage1_cry_detection_enabled", True):
        return True, 1.0

    mode = str(CONFIG.get("stage1_mode", "panns_audioset")).lower().strip()
    allow_heuristic_fallback = bool(CONFIG.get("stage1_panns_fallback_to_heuristic", False))

    if mode == "panns_audioset":
        name = str(CONFIG.get("stage1_panns_onnx_filename", "panns_stage1_baby_so_gate.onnx"))
        path = resolve_sidecar_onnx_path(name)
        if os.path.isfile(path):
            try:
                return passes_panns_audioset_gate(waveform)
            except Exception as e:
                if allow_heuristic_fallback:
                    if not _panns_fallback_logged:
                        print(
                            f"  Stage 1: PANNs gate failed ({e}); heuristic fallback "
                            f"(stage1_panns_fallback_to_heuristic=True).",
                            flush=True,
                        )
                        _panns_fallback_logged = True
                    return passes_cry_gate_heuristic(waveform)
                if CONFIG.get("stage1_log_panns_errors", True):
                    print(f"  Stage 1: PANNs gate error ({e}) — rejecting window.", flush=True)
                return False, 0.0

        if allow_heuristic_fallback:
            if not _panns_fallback_logged:
                print(
                    f"  Stage 1: PANNs ONNX missing ({path}); heuristic fallback "
                    f"(stage1_panns_fallback_to_heuristic=True).",
                    flush=True,
                )
                _panns_fallback_logged = True
            return passes_cry_gate_heuristic(waveform)

        if not _panns_fallback_logged:
            print(
                f"  Stage 1: PANNs ONNX missing ({path}); rejecting window. "
                f'Deploy «{os.path.basename(name)}» or enable heuristic fallback in CONFIG.',
                flush=True,
            )
            _panns_fallback_logged = True
        return False, 0.0

    return passes_cry_gate_heuristic(waveform)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    sr = CONFIG["sample_rate"]
    n = CONFIG["n_samples"]
    noise = rng.standard_normal(n).astype(np.float32) * 0.02
    t = np.arange(n, dtype=np.float32) / sr
    cry_like = 0.35 * np.sin(2 * np.pi * 450 * t).astype(np.float32)
    mixed = np.clip(noise + cry_like, -1.0, 1.0)
    p1, s1 = passes_cry_gate_heuristic(mixed)
    p2, s2 = passes_cry_gate_heuristic(noise)
    print(f"heuristic synthetic-ish cry window: pass={p1} likeness={s1:.3f}")
    print(f"heuristic noise-only window:        pass={p2} likeness={s2:.3f}")
