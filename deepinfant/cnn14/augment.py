"""
PhilCry — artificially vary training audio so the model doesn’t memorize exact clips.

What this file does
-------------------
Applies random-but-realistic distortions (time shift, pitch, noise, etc.) to **training** waveforms
only — validation and test clips stay untouched.

Plain idea
----------
If we only ever showed the same 100 recordings, the network might “cheat” and recognize
**those files** instead of learning **what cries sound like in general**.

So during training we randomly tweak each clip: shift it in time, change pitch slightly,
add a little hiss, mix quiet room noise, etc. That forces the model to focus on cry shape,
not background quirks.

**Never** use this on validation or test data — we need honest scores on unmodified clips.
"""

import os
import sys
import warnings
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG

# We load optional “room noise” WAV files once and keep them in memory (faster than reopening every batch).
_bg_noise_cache = None
_bg_noise_loaded = False


def _load_bg_noise():
    """
    Read every .wav in the background_noise folder into RAM.

    If the folder is missing or empty, we just skip noise-mixing later (with a warning).
    """
    global _bg_noise_cache, _bg_noise_loaded
    if _bg_noise_loaded:
        return _bg_noise_cache

    _bg_noise_loaded = True
    bg_dir = CONFIG['background_noise_dir']

    if not os.path.isdir(bg_dir):
        warnings.warn(f"Background noise directory not found: {bg_dir}")
        _bg_noise_cache = []
        return _bg_noise_cache

    wav_files = [f for f in os.listdir(bg_dir) if f.lower().endswith('.wav')]
    if len(wav_files) == 0:
        warnings.warn(f"Background noise directory is empty: {bg_dir}")
        _bg_noise_cache = []
        return _bg_noise_cache

    _bg_noise_cache = []
    sr_target = CONFIG['sample_rate']
    for wf in wav_files:
        try:
            y, sr = librosa.load(os.path.join(bg_dir, wf), sr=sr_target, mono=True)
            _bg_noise_cache.append(y)
        except Exception as e:
            warnings.warn(f"Failed to load BG noise {wf}: {e}")

    print(f"  Loaded {len(_bg_noise_cache)} background noise files")
    return _bg_noise_cache


def augment_waveform(y: np.ndarray, sr: int = None, bg_noise_prob: float = None) -> np.ndarray:
    """
    Randomly perturb one training clip (always 5 seconds / n_samples long on exit).

    Each effect only runs with a probability from CONFIG (e.g. 40% chance of time shift).
    Think of it like “roll dice” for each type of distortion.
    """
    n_samples = CONFIG['n_samples']  # must stay fixed so the spectrogram size never changes
    sr = int(sr if sr is not None else CONFIG['sample_rate'])
    rng = np.random.default_rng()

    # Chance of mixing a clutter noise clip under the cry (Phase 3 can make this more aggressive).
    base_bg = float(CONFIG.get('aug_default_bg_noise_prob', 0.4))
    _bg_noise_p = bg_noise_prob if bg_noise_prob is not None else base_bg

    # Load all the probability thresholds and strength numbers from settings.
    p_shift = float(CONFIG.get('aug_time_shift_prob', 0.40))
    max_shift_s = float(CONFIG.get('aug_time_shift_max_seconds', 0.2))
    p_pitch = float(CONFIG.get('aug_pitch_shift_prob', 0.30))
    semi = float(CONFIG.get('aug_pitch_shift_semitones', 1.0))
    p_stretch = float(CONFIG.get('aug_time_stretch_prob', 0.30))
    st_min = float(CONFIG.get('aug_time_stretch_min_rate', 0.95))
    st_max = float(CONFIG.get('aug_time_stretch_max_rate', 1.05))
    p_gnoise = float(CONFIG.get('aug_gaussian_noise_prob', 0.30))
    g_snr_hi = float(CONFIG.get('aug_gaussian_snr_db_max', 40.0))
    g_snr_lo = float(CONFIG.get('aug_gaussian_snr_db_min', 30.0))
    p_vol = float(CONFIG.get('aug_volume_prob', 0.40))
    vol_db = float(CONFIG.get('aug_volume_db_range', 2.0))
    bg_snr_lo = float(CONFIG.get('aug_bg_noise_snr_db_min', 5.0))
    bg_snr_hi = float(CONFIG.get('aug_bg_noise_snr_db_max', 20.0))

    y = y.copy()  # Never mutate the shared .npy array sitting on disk.

    # --- Slide the cry earlier/later in the 5-second window (wrap-around) ---
    if rng.random() < p_shift:
        max_shift = int(max_shift_s * sr)
        shift = rng.integers(-max_shift, max_shift + 1)
        y = np.roll(y, shift)

    # --- Nudge pitch up/down a little (baby might sound slightly higher/lower) ---
    if rng.random() < p_pitch:
        n_steps = rng.uniform(-semi, semi)
        y = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)
        if len(y) < n_samples:
            y = np.pad(y, (0, n_samples - len(y)), mode='constant')
        elif len(y) > n_samples:
            y = y[:n_samples]

    # --- Slightly speed up / slow down (temperament change without huge warping) ---
    if rng.random() < p_stretch:
        rate = rng.uniform(st_min, st_max)
        y = librosa.effects.time_stretch(y=y, rate=rate)
        if len(y) < n_samples:
            pad_total = n_samples - len(y)
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            y = np.pad(y, (pad_left, pad_right), mode='constant')
        elif len(y) > n_samples:
            start = (len(y) - n_samples) // 2
            y = y[start:start + n_samples]

    # --- Sprinkle electronic hiss at a random loudness (simulates cheap mic noise) ---
    if rng.random() < p_gnoise:
        snr_db = rng.uniform(g_snr_lo, g_snr_hi)
        signal_power = np.mean(y ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = rng.normal(0, np.sqrt(noise_power + 1e-10), len(y)).astype(np.float32)
        y = y + noise

    # --- Turn gain knob slightly up or down ---
    if rng.random() < p_vol:
        db_delta = rng.uniform(-vol_db, vol_db)
        scale = 10 ** (db_delta / 20.0)
        y = y * scale

    # --- Blend a random room-noise recording under the cry at random strength ---
    if rng.random() < _bg_noise_p:
        bg_noises = _load_bg_noise()
        if len(bg_noises) > 0:
            bg = bg_noises[rng.integers(0, len(bg_noises))]

            if len(bg) < n_samples:
                repeats = int(np.ceil(n_samples / len(bg)))
                bg = np.tile(bg, repeats)[:n_samples]
            elif len(bg) > n_samples:
                start = rng.integers(0, len(bg) - n_samples + 1)
                bg = bg[start:start + n_samples]

            snr_db = rng.uniform(bg_snr_lo, bg_snr_hi)
            rms_signal = np.sqrt(np.mean(y ** 2) + 1e-10)
            rms_noise = np.sqrt(np.mean(bg ** 2) + 1e-10)
            target_rms = rms_signal / (10 ** (snr_db / 20.0))
            bg = bg * (target_rms / rms_noise)

            y = y + bg

    # Put loudness back into a standard range so the next step (spectrogram) behaves predictably.
    y = np.clip(y / (np.abs(y).max() + 1e-8), -1.0, 1.0)
    y = y.astype(np.float32)

    # Guarantee exactly 5 seconds — pad with silence or trim if any librosa step changed length.
    if len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)), mode='constant')
    elif len(y) > n_samples:
        y = y[:n_samples]

    return y


if __name__ == '__main__':
    print("Testing augment_waveform...")
    test = np.random.randn(CONFIG['n_samples']).astype(np.float32)
    test = test / (np.abs(test).max() + 1e-8)
    result = augment_waveform(test)
    print(f"  Input shape:  {test.shape}")
    print(f"  Output shape: {result.shape}")
    print(f"  Output dtype: {result.dtype}")
    print(f"  Value range:  [{result.min():.4f}, {result.max():.4f}]")
    print("  ✓ Augmentation OK")
