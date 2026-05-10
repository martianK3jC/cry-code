"""
PhilCry — from messy recorder files to a **standard 5-second clip** every script can use.

What this file does
-------------------
Scans raw ``.wav`` folders, cleans and pads/truncates each recording to one standard tensor, saves
per-clip ``.npy`` files plus ``manifest.csv`` — the starting point for training and evaluation.

In plain English
----------------
Microphones save sound as a .wav file. The math model, though, wants **exactly** the same
layout for every example: 5 seconds long, one channel, 16,000 dots per second, numbers
between -1 and 1. This file is the “factory” that cleans and resizes each recording.

Why folder names matter
-----------------------
We guess the cry label from the **first folder** under your data folder: e.g. ``hungry/my_clip.wav``.
If the folder name doesn’t match the expected words, that file is skipped.

Outputs
-------
  • Many small ``.npy`` files (one cleaned clip each), sorted into subfolders by cry type.
  • ``manifest.csv`` — a spreadsheet listing clip path + label for downstream steps.

The Raspberry Pi uses a **copy** of this logic — keep them identical after export.
"""

import hashlib
import os
import sys
import warnings
from collections import Counter
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import noisereduce as nr

# When this file is executed as ``python preprocess.py`` or imported from rpi5/, Python
# must find config.py next to this file — prepend this directory to sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG


def _normalize_folder_token(name: str) -> str:
    """Collapse folder spelling variants: lower case, strip spaces/dashes/underscores."""
    return ''.join(c for c in name.strip().lower() if c not in ' -_')


# Maps the *first* path component under raw_dir (e.g. "Hungry_clips") to CONFIG['label_map'] keys.
# Order matters: longer/more specific prefixes should not be needed here; first match wins per top folder.
_CLASS_PREFIX_ORDER = [
    ('bellypain', 'belly_pain'),
    ('discomfort', 'discomfort'),
    ('burping', 'burping'),
    ('hungry', 'hungry'),
    ('sleepy', 'sleepy'),
    ('tired', 'sleepy'),  # synonym for sleepy class
]


def _class_from_relpath(raw_dir: str, filepath: str) -> str | None:
    """
    Given a WAV path under raw_dir, read the top-level folder name and map it to a class string.
    Returns None if the layout does not match (file skipped later).
    """
    rel = os.path.relpath(filepath, raw_dir)
    parts = rel.split(os.sep)
    if len(parts) < 2:
        # Need at least <class_folder>/<file.wav>
        return None
    top = _normalize_folder_token(parts[0])
    for prefix, class_name in _CLASS_PREFIX_ORDER:
        if top.startswith(prefix):
            return class_name
    return None


def discover_labeled_wav_paths(raw_dir: str) -> list[tuple[str, str]]:
    """
    Scan raw_dir recursively for .wav files with recognizable class folders.

    Returns
    -------
    Sorted list of (absolute_wav_path, class_name) for all accepted files.
    """
    if not os.path.isdir(raw_dir):
        return []

    found: list[tuple[str, str]] = []
    for root, _, files in os.walk(raw_dir):
        for f in files:
            if not f.lower().endswith('.wav'):
                continue
            filepath = os.path.join(root, f)
            class_name = _class_from_relpath(raw_dir, filepath)
            if class_name is None:
                continue
            found.append((filepath, class_name))

    found.sort(key=lambda x: (x[1], x[0]))
    return found


def _estimate_snr(y):
    """
    crude SNR in dB: overall RMS vs RMS of quietest 10% of short-time frames.
    Used only to decide whether to run spectral noise reduction.
    """
    rms_signal = np.sqrt(np.mean(y ** 2))
    # Estimate noise from the quietest 10% of frames
    frame_len = 1024
    n_frames = len(y) // frame_len
    if n_frames < 2:
        return 0.0
    frames = y[:n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    noise_rms = np.percentile(frame_rms, 10)
    if noise_rms < 1e-10:
        return 100.0  # essentially no noise
    return 20 * np.log10(rms_signal / (noise_rms + 1e-10))


def preprocess_file(filepath: str) -> np.ndarray | None:
    """
    Convert one WAV file to model input waveform or reject it.

    Steps (must stay aligned with training / ONNX / Pi):
      1. Read header + load audio
      2. Mono + resample to CONFIG sample_rate
      3. Optional denoise if SNR is low
      4. Trim silence
      5. Pad/center-crop to exactly CONFIG['n_samples']
      6. Peak-normalize and float32 clip

    Returns
    -------
    (n_samples,) float32 or None if QC failed.
    """
    sr_target = CONFIG['sample_rate']       # 16000
    n_samples = CONFIG['n_samples']          # 80000

    # ── Step 1: Inspect & validate ────────────────────────────────────
    # Make sure the file is readable audio and not absurdly short, long, or low quality.
    try:
        info = sf.info(filepath)
    except Exception as e:
        warnings.warn(f"Cannot read {filepath}: {e}")
        return None

    duration = info.duration
    native_sr = info.samplerate

    if duration < 0.5 or duration > 30.0:
        warnings.warn(f"Duration {duration:.2f}s out of range [0.5, 30]: {filepath}")
        return None
    if native_sr < 8000:
        warnings.warn(f"Sample rate {native_sr} < 8000: {filepath}")
        return None

    # Full-decoding load (librosa); sr=None keeps native rate until we resample.
    try:
        y, sr = librosa.load(filepath, sr=None, mono=False)
    except Exception as e:
        warnings.warn(f"Failed to load {filepath}: {e}")
        return None

    if np.max(np.abs(y)) < 0.01:
        warnings.warn(f"Peak amplitude < 0.01 (silent file): {filepath}")
        return None

    # ── Step 2: Mono conversion ───────────────────────────────────────
    # If stereo, collapse to one channel (average ears) so math stays simple.
    if y.ndim > 1:
        y = librosa.to_mono(y)

    # ── Step 3: Resample → 16,000 Hz ─────────────────────────────────
    # Different recorders use different “density” of samples; we retime everything to one standard.
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target, res_type='kaiser_best')
        sr = sr_target

    # ── Step 4: Noise reduction ───────────────────────────────────────
    # If the clip sounds staticky vs quiet, run a gentle cleanup (optional heuristic).
    snr = _estimate_snr(y)
    if snr <= 30.0:
        y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.8, stationary=True)

    # ── Step 5: Silence trimming ──────────────────────────────────────
    # Chomp long quiet edges so the cry sits more in the middle of the window.
    y_trimmed, _ = librosa.effects.trim(y, top_db=40)
    y = y_trimmed

    # ── Step 6: Post-trim quality check ───────────────────────────────
    # If trimming killed almost everything, throw the clip away — nothing left to learn from.
    post_trim_duration = len(y) / sr
    if post_trim_duration < 0.5:
        warnings.warn(f"Post-trim duration {post_trim_duration:.2f}s < 0.5s: {filepath}")
        return None

    # ── Step 7: Duration normalise → exactly 5.0 s / 80,000 samples ──
    # Pad with silence (baby stopped early) or crop center (baby kept crying a long time).
    if len(y) < n_samples:
        # Symmetric zero-pad (quiet cry shorter than 5 s)
        pad_total = n_samples - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode='constant', constant_values=0)
    elif len(y) > n_samples:
        # Centre crop (long recording — keep middle 5 s)
        start = (len(y) - n_samples) // 2
        y = y[start:start + n_samples]

    # ── Step 8: Peak amplitude normalisation ──────────────────────────
    # Make the loudest moment touch “full scale” so quiet and loud homes look similar to the model.
    y = y / (np.max(np.abs(y)) + 1e-8)

    # ── Step 9: Cast float32, clip [−1.0, 1.0] ───────────────────────
    # Final safety so numbers always stay in the range neural code expects.
    y = np.clip(y.astype(np.float32), -1.0, 1.0)

    assert y.shape == (n_samples,), f"Expected shape ({n_samples},), got {y.shape}"
    assert y.dtype == np.float32, f"Expected float32, got {y.dtype}"

    return y


def preprocess_dataset(raw_dir: str, out_dir: str) -> pd.DataFrame:
    """
    Batch version: every labeled WAV under raw_dir → .npy on disk + table row.

    Produces
    --------
    DataFrame columns: filepath (to .npy), label (int), label_name (str).
    Side effect: excluded_files.csv lists QC failures for auditing.
    """
    label_map = CONFIG['label_map']
    assignments = discover_labeled_wav_paths(raw_dir)

    if not assignments:
        print(f"  [WARN] No labeled WAV files found under: {raw_dir}")
        return pd.DataFrame()

    counts = Counter(c for _, c in assignments)
    print(f"  Discovered WAVs by class: {dict(sorted(counts.items()))}")

    records = []
    excluded = []

    for filepath, class_name in assignments:
        # Output layout: out_dir/<class_name>/<unique>.npy
        out_class_dir = os.path.join(out_dir, class_name)
        os.makedirs(out_class_dir, exist_ok=True)

        # Filename from relative path — sanitize characters for cross-platform paths.
        rel = os.path.relpath(filepath, raw_dir)
        safe_base = ''.join(
            ch if ch.isalnum() or ch in '.-_' else '_' for ch in rel
        )
        if len(safe_base) > 200:
            # Avoid huge paths — short hash + original basename
            digest = hashlib.sha256(filepath.encode()).hexdigest()[:12]
            safe_base = digest + '_' + os.path.splitext(os.path.basename(filepath))[0]
        npy_name = os.path.splitext(safe_base)[0] + '.npy'

        result = preprocess_file(filepath)

        if result is None:
            excluded.append({
                'filename': rel,
                'class': class_name,
                'reason': 'Failed QC check',
            })
            continue

        npy_path = os.path.join(out_class_dir, npy_name)
        np.save(npy_path, result)

        records.append({
            'filepath': npy_path,
            'label': label_map[class_name],
            'label_name': class_name,
        })

    # Save excluded files report
    if excluded:
        excluded_df = pd.DataFrame(excluded)
        excluded_path = os.path.join(out_dir, 'excluded_files.csv')
        excluded_df.to_csv(excluded_path, index=False)
        print(f"  Excluded {len(excluded)} files → {excluded_path}")

    df = pd.DataFrame(records)
    print(f"\n  ✓ Preprocessed {len(df)} files total")
    return df


if __name__ == '__main__':
    print("=" * 60)
    print("PhilCry — Audio Preprocessing")
    print("=" * 60)

    raw_dir = CONFIG['raw_donate_dir']
    out_dir = CONFIG['processed_donate_dir']

    print(f"Input:  {raw_dir}")
    print(f"Output: {out_dir}")
    print()

    df = preprocess_dataset(raw_dir, out_dir)

    print(f"\nClass distribution:")
    print(df.groupby('label_name').size().to_string())
    print(f"\nTotal: {len(df)} preprocessed samples")

    # Manifest drives dataset.py stratified splits.
    manifest_path = os.path.join(out_dir, 'manifest.csv')
    df.to_csv(manifest_path, index=False)
    print(f"Manifest saved: {manifest_path}")
