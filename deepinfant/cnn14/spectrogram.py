"""
PhilCry — turning a 5-second waveform into a “picture” the neural network looks at.

What this file does
-------------------
Converts one cleaned waveform array into a log-mel spectrogram tensor (and a PANNs gate variant)
that ``model.py`` consumes — must stay in sync with the Pi copy of this logic.

Plain explanation
-----------------
Sound is a wiggle in time. A spectrogram is a **heat map**: time left-to-right, pitch
(pitch height) bottom-to-top, and brightness = energy. Cries have energy bunched in
certain patterns; the model learns those patterns.

This file’s main job: (80,000 numbers) → (128 rows × 155 columns × 1 “color channel”).

Important: the Pi uses a copy of this file — training and the device must match.

Two versions of the picture
----------------------------
  • compute_log_mel — for the 5-class cry classifier (extra normalization so training is stable).
  • compute_log_mel_panns_audioset_gate — for a lighter “is this cry-like?” check using a
    pretrained sound tagger; it expects a simpler kind of picture.
"""

import os
import sys
import numpy as np
import librosa  # audio math library

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG


def compute_log_mel(waveform: np.ndarray) -> np.ndarray:
    """
    Build the classifier’s input image from one cleaned 5-second recording.

    Input: one long list of samples (80,000 samples at 16,000 samples per second).
    Output: a small 3-D array (height, width, one channel) ready for the CNN.
    """
    # Read audio/spectrogram settings from shared config (must match training + Pi).
    sr = CONFIG['sample_rate']          # samples per second (16k)
    n_fft = CONFIG['n_fft']             # short window length for frequency analysis
    hop_length = CONFIG['hop_length']   # how far we slide the window between columns
    n_mels = CONFIG['n_mels']           # how many “pitch buckets” (mel bands) we use vertically
    fmin = CONFIG['fmin']               # lowest frequency we care about
    fmax = CONFIG['fmax']               # highest frequency we care about (baby cries live here)

    # Step 1: Short-Time Fourier Transform — slices time into columns of frequency content.
    D = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length, window='hann', center=False)

    # Step 2: Power = how loud each frequency is in each slice (square of amplitude).
    S_power = np.abs(D) ** 2

    # Step 3: Mel filterbank — groups raw frequencies into bins that mimic human hearing.
    mel_basis = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    S_mel = mel_basis @ S_power   # shape: (n_mels, time_steps)

    # Step 4: Log scale — turns multiplicative differences into “readable” brightness steps.
    S_log = 10.0 * np.log10(S_mel / (S_mel.max() + 1e-10) + 1e-10)

    # Step 5: Z-score per clip — center the whole image so this cry is “compared to itself”
    # (helps the model when recording volume varies).
    mean = S_log.mean()
    std = S_log.std() + 1e-8
    S_norm = (S_log - mean) / std

    # Step 6: Add a trailing “1” dimension — neural nets often expect (…, channels) like a photo’s RGB.
    S_out = np.expand_dims(S_norm, axis=-1).astype(np.float32)  # (128, 155, 1)

    assert S_out.shape == tuple(CONFIG['spec_shape']), \
        f"Expected shape {CONFIG['spec_shape']}, got {S_out.shape}"
    assert S_out.dtype == np.float32

    return S_out


def compute_log_mel_panns_audioset_gate(waveform: np.ndarray) -> np.ndarray:
    """
    Same **shape** picture as above, but tuned for the pretrained “AudioSet” cry tagger.

    That older model was trained on log-power mels without the extra per-clip z-scaling.
    If we gave it the classifier picture, its scores would look “dead.”
    """
    sr = int(CONFIG['sample_rate'])
    n_fft = CONFIG['n_fft']
    hop_length = CONFIG['hop_length']
    n_mels = CONFIG['n_mels']
    fmin = float(CONFIG.get('stage1_panns_gate_fmin', CONFIG['fmin']))
    fmax = float(CONFIG.get('stage1_panns_gate_fmax', CONFIG['fmax']))
    amin = float(CONFIG.get('stage1_panns_gate_log_amin', 1e-10))

    # Same STFT + mel path, but log-power only (no max-normalize + z-score on the classifier path).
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
    # Self-test: random noise → make sure shape/dtype are correct.
    print("Testing compute_log_mel with random waveform...")
    test_waveform = np.random.randn(CONFIG['n_samples']).astype(np.float32)
    result = compute_log_mel(test_waveform)
    print(f"  Input shape:  ({CONFIG['n_samples']},)")
    print(f"  Output shape: {result.shape}")
    print(f"  Output dtype: {result.dtype}")
    print(f"  Value range:  [{result.min():.3f}, {result.max():.3f}]")
    print("  ✓ Spectrogram computation OK")