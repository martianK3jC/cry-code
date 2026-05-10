"""
PhilCry — Log-Mel Spectrogram Computation
Converts preprocessed (80,000,) float32 waveform → (128, 155, 1) float32 tensor.
This exact file is also deployed to the RPi5 — do NOT have two versions.
"""

import os
import sys
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG


def compute_log_mel(waveform: np.ndarray) -> np.ndarray:
    """
    6-step log-mel spectrogram computation.

    Input:  (80000,) float32 numpy array
    Output: (128, 155, 1) float32 numpy array
    """
    sr = CONFIG['sample_rate']          # 16000
    n_fft = CONFIG['n_fft']             # 1024
    hop_length = CONFIG['hop_length']   # 512
    n_mels = CONFIG['n_mels']           # 128
    fmin = CONFIG['fmin']               # 0
    fmax = CONFIG['fmax']               # 8000

    # ── Step 1: STFT ─────────────────────────────────────────────────
    # N=1024, H=512, Hann window → 155×513 complex
    D = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length, window='hann', center=False)

    # ── Step 2: Power spectrum ────────────────────────────────────────
    # |X|² → 155×513 real
    S_power = np.abs(D) ** 2

    # ── Step 3: Mel filterbank ────────────────────────────────────────
    # 128 bands, 0–8kHz → 155×128
    mel_basis = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    S_mel = mel_basis @ S_power   # (128, n_frames)

    # ── Step 4: Log compression ───────────────────────────────────────
    # 10·log10(·) → [−80, 0] dB
    S_log = 10.0 * np.log10(S_mel / (S_mel.max() + 1e-10) + 1e-10)

    # ── Step 5: Z-score normalisation (per sample) ────────────────────
    mean = S_log.mean()
    std = S_log.std() + 1e-8
    S_norm = (S_log - mean) / std

    # ── Step 6: Reshape → (128, 155, 1) ──────────────────────────────
    # librosa returns (n_mels, n_frames) = (128, 155)
    # Transpose to (155, 128) then reshape to (128, 155, 1)
    # so mel-bin axis is axis-0
    S_out = np.expand_dims(S_norm, axis=-1).astype(np.float32)  # (128, 155, 1)

    assert S_out.shape == tuple(CONFIG['spec_shape']), \
        f"Expected shape {CONFIG['spec_shape']}, got {S_out.shape}"
    assert S_out.dtype == np.float32

    return S_out


def compute_log_mel_panns_audioset_gate(waveform: np.ndarray) -> np.ndarray:
    """
    Log-mel for Stage-1 **PANNs AudioSet** ONNX (``export_panns_cry_gate.py``).

    Kong Cnn14 was trained on log-power mel **without** PhilCry's per-clip max scaling or
    z-score. Feeding classifier-style features into ``fc_audioset`` drives tag scores to ~0.

    Shape matches ``compute_log_mel``: (128, 155, 1). Tune fmin/fmax via CONFIG
    ``stage1_panns_gate_*``.
    """
    sr = int(CONFIG['sample_rate'])
    n_fft = CONFIG['n_fft']
    hop_length = CONFIG['hop_length']
    n_mels = CONFIG['n_mels']
    fmin = float(CONFIG.get('stage1_panns_gate_fmin', CONFIG['fmin']))
    fmax = float(CONFIG.get('stage1_panns_gate_fmax', CONFIG['fmax']))
    amin = float(CONFIG.get('stage1_panns_gate_log_amin', 1e-10))

    D = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length, window='hann', center=False)
    S_power = np.abs(D) ** 2
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    S_mel = mel_basis @ S_power
    S_log = 10.0 * np.log10(np.maximum(S_mel, amin))
    S_out = np.expand_dims(S_log, axis=-1).astype(np.float32)

    assert S_out.shape == tuple(CONFIG['spec_shape']), \
        f"Expected shape {CONFIG['spec_shape']}, got {S_out.shape}"
    assert S_out.dtype == np.float32

    return S_out


if __name__ == '__main__':
    # Quick test with a random waveform
    print("Testing compute_log_mel with random waveform...")
    test_waveform = np.random.randn(CONFIG['n_samples']).astype(np.float32)
    result = compute_log_mel(test_waveform)
    print(f"  Input shape:  ({CONFIG['n_samples']},)")
    print(f"  Output shape: {result.shape}")
    print(f"  Output dtype: {result.dtype}")
    print(f"  Value range:  [{result.min():.3f}, {result.max():.3f}]")
    print("  ✓ Spectrogram computation OK")
