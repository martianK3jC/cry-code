"""
PhilCry — 9-Step Audio Preprocessing Pipeline
Standardises every raw WAV file into an identical (80,000,) float32 numpy array.
This exact file is also deployed to the RPi5 — do NOT have two versions.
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

# Ensure sibling imports resolve when run as a script from cnn14/ or copied into rpi5/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CONFIG


def _normalize_folder_token(name: str) -> str:
    """Lowercase + strip; drop spaces, hyphens, underscores for loose folder matching."""
    return ''.join(c for c in name.strip().lower() if c not in ' -_')


# First path segment under raw_dir (e.g. Google Drive export folder) → CONFIG label key.
# Normalized segment must start with one of these prefixes (longest match first).
_CLASS_PREFIX_ORDER = [
    ('bellypain', 'belly_pain'),
    ('discomfort', 'discomfort'),
    ('burping', 'burping'),
    ('hungry', 'hungry'),
    ('sleepy', 'sleepy'),
    ('tired', 'sleepy'),
]


def _class_from_relpath(raw_dir: str, filepath: str) -> str | None:
    rel = os.path.relpath(filepath, raw_dir)
    parts = rel.split(os.sep)
    if len(parts) < 2:
        return None
    top = _normalize_folder_token(parts[0])
    for prefix, class_name in _CLASS_PREFIX_ORDER:
        if top.startswith(prefix):
            return class_name
    return None


def discover_labeled_wav_paths(raw_dir: str) -> list[tuple[str, str]]:
    """
    Find all .wav under raw_dir and assign class from the top-level folder under
    raw_dir (flat donate_a_cry: hungry/file.wav, or nested: Hungry-export-id/.../file.wav).
    Returns sorted list of (absolute_path, class_name).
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
    """Estimate SNR in dB using RMS of signal vs noise floor."""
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
    9-step preprocessing pipeline.
    Returns (80000,) float32 array or None if file fails QC.
    """
    sr_target = CONFIG['sample_rate']       # 16000
    n_samples = CONFIG['n_samples']          # 80000

    # ── Step 1: Inspect & validate ────────────────────────────────────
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

    # Load audio
    try:
        y, sr = librosa.load(filepath, sr=None, mono=False)
    except Exception as e:
        warnings.warn(f"Failed to load {filepath}: {e}")
        return None

    if np.max(np.abs(y)) < 0.01:
        warnings.warn(f"Peak amplitude < 0.01 (silent file): {filepath}")
        return None

    # ── Step 2: Mono conversion ───────────────────────────────────────
    if y.ndim > 1:
        y = librosa.to_mono(y)

    # ── Step 3: Resample → 16,000 Hz ─────────────────────────────────
    if sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target, res_type='kaiser_best')
        sr = sr_target

    # ── Step 4: Noise reduction ───────────────────────────────────────
    snr = _estimate_snr(y)
    if snr <= 30.0:
        y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.8, stationary=True)

    # ── Step 5: Silence trimming ──────────────────────────────────────
    y_trimmed, _ = librosa.effects.trim(y, top_db=40)
    y = y_trimmed

    # ── Step 6: Post-trim quality check ───────────────────────────────
    post_trim_duration = len(y) / sr
    if post_trim_duration < 0.5:
        warnings.warn(f"Post-trim duration {post_trim_duration:.2f}s < 0.5s: {filepath}")
        return None

    # ── Step 7: Duration normalise → exactly 5.0 s / 80,000 samples ──
    if len(y) < n_samples:
        # Symmetric zero-pad
        pad_total = n_samples - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode='constant', constant_values=0)
    elif len(y) > n_samples:
        # Centre-extract
        start = (len(y) - n_samples) // 2
        y = y[start:start + n_samples]

    # ── Step 8: Peak amplitude normalisation ──────────────────────────
    y = y / (np.max(np.abs(y)) + 1e-8)

    # ── Step 9: Cast float32, clip [−1.0, 1.0] ───────────────────────
    y = np.clip(y.astype(np.float32), -1.0, 1.0)

    assert y.shape == (n_samples,), f"Expected shape ({n_samples},), got {y.shape}"
    assert y.dtype == np.float32, f"Expected float32, got {y.dtype}"

    return y


def preprocess_dataset(raw_dir: str, out_dir: str) -> pd.DataFrame:
    """
    Discover .wav under raw_dir (flat class dirs or nested Drive-style exports).
    Save each processed array as out_dir/class_name/<unique>.npy
    Return dataframe: columns = [filepath, label, label_name]
    Also writes excluded_files.csv in out_dir.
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
        out_class_dir = os.path.join(out_dir, class_name)
        os.makedirs(out_class_dir, exist_ok=True)

        rel = os.path.relpath(filepath, raw_dir)
        safe_base = ''.join(
            ch if ch.isalnum() or ch in '.-_' else '_' for ch in rel
        )
        if len(safe_base) > 200:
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

    # Save manifest
    manifest_path = os.path.join(out_dir, 'manifest.csv')
    df.to_csv(manifest_path, index=False)
    print(f"Manifest saved: {manifest_path}")
