"""
PhilCry — ONNX Inference Engine (RPi5)
Load ONNX model and run inference on spectrogram tensors.
Applies confidence filtering. Returns predicted class name and confidence.
"""

import os

import numpy as np
import onnxruntime as ort
from config import CONFIG
from spectrogram import compute_log_mel, compute_log_mel_panns_audioset_gate


def resolve_onnx_model_path(cli_override: str | None = None) -> str:
    """
    Path to the ONNX file for Pi or dev.

    CONFIG may store a laptop/Pi-specific absolute path; if that file is missing,
    fall back to ``<rpi5_dir>/<basename>`` or ``<cwd>/<basename>`` so both
    ``philcry_final.onnx`` and ``philcry_phase2.onnx`` work when placed next to main.py.
    """
    raw = (
        str(cli_override).strip()
        if cli_override and str(cli_override).strip()
        else str(CONFIG.get("onnx_filename", "philcry_final.onnx")).strip()
    )
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    bn = os.path.basename(raw)
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.getcwd()):
        cand = os.path.join(folder, bn)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return raw


def resolve_sidecar_onnx_path(filename: str) -> str:
    """
    Resolve an auxiliary ONNX next to ``rpi5/``, cwd, or ``<project_root>/export/``.

    Pi deployments usually keep ``panns_stage1_baby_so_gate.onnx`` (or legacy ``panns_baby_cry_gate.onnx``)
    beside ``main.py``; dev trees may
    only have it under ``deepinfant/export/`` after ``export_panns_cry_gate.py``.
    """
    raw = str(filename).strip()
    if os.path.isfile(raw):
        return os.path.abspath(raw)
    bn = os.path.basename(raw)
    here = os.path.dirname(os.path.abspath(__file__))
    deepinf_parent = os.path.dirname(here)

    ordered: list[str] = [
        os.path.join(here, bn),
        os.path.join(os.getcwd(), bn),
        os.path.join(deepinf_parent, 'export', bn),
    ]
    pr = CONFIG.get('project_root')
    if isinstance(pr, str) and pr.strip():
        ordered.append(os.path.join(os.path.abspath(pr.strip()), 'export', bn))

    for cand in ordered:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return raw


# Edge-trigger mic-floor logs (avoid flooding journal every 5 s when ALSA is silent).
_infer_prev_input_above_mic_floor = True


# Reverse label map: index → class name
LABELS = {0: 'hungry', 1: 'sleepy', 2: 'burping', 3: 'discomfort', 4: 'belly_pain'}


def _blend_onnx_probs_with_filipino_priors(probs: np.ndarray) -> np.ndarray:
    """
    Re-weight normalized ONNX softmax by Filipino train prevalence.
    expo→0 leaves probs ~unchanged; expo=1 multiplies by priors then renormalizes.
    """
    expo = float(CONFIG.get('infer_prior_exponent', 0.0))
    if expo <= 1e-9:
        return probs.astype(np.float64)
    pri = CONFIG.get('infer_filipino_train_prior')
    if pri is None or len(pri) != len(probs):
        return probs.astype(np.float64)
    prior = np.maximum(np.asarray(pri, dtype=np.float64), 1e-10)
    prior /= prior.sum()
    pp = probs.astype(np.float64)
    boosted = pp * np.power(prior, expo)
    total = boosted.sum()
    if total < 1e-12:
        return pp / (pp.sum() + 1e-12)
    return boosted / total


def _maybe_apply_filipino_priors(raw_probs: np.ndarray) -> np.ndarray:
    """
    Blend toward dataset priors only when ONNX is ambiguous. If the model already
    separates winners (e.g. belly_pain vs discomfort), keep raw softmax so rare
    distinctive classes are not pulled into hungry/discomfort.
    """
    rp = np.asarray(raw_probs, dtype=np.float64)
    rp = np.maximum(rp, 1e-12)
    rp /= rp.sum()

    if not CONFIG.get('infer_apply_filipino_priors', False):
        return rp

    sp = np.sort(rp)
    top = float(sp[-1])
    gap = float(sp[-1] - sp[-2])

    if CONFIG.get('infer_prior_blend_always', False):
        return _blend_onnx_probs_with_filipino_priors(rp)

    gap_lt = float(CONFIG.get('infer_prior_blend_only_if_top_two_gap_below', 0.16))
    top_lt = float(CONFIG.get('infer_prior_blend_only_if_max_prob_below', 0.48))
    ambiguous = gap < gap_lt and top < top_lt
    if ambiguous:
        return _blend_onnx_probs_with_filipino_priors(rp)
    return rp


def _estimate_snr(y):
    """Estimate SNR in dB using RMS of signal vs noise floor."""
    rms_signal = np.sqrt(np.mean(y ** 2))
    frame_len = 1024
    n_frames = len(y) // frame_len
    if n_frames < 2:
        return 0.0
    frames = y[:n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    noise_rms = np.percentile(frame_rms, 10)
    if noise_rms < 1e-10:
        return 100.0
    return 20 * np.log10(rms_signal / (noise_rms + 1e-10))


def _prep_waveform_window_for_inference(waveform: np.ndarray) -> np.ndarray | None:
    """
    Mic-floor, NR, trim, silence gates, crop/pad to ``n_samples`` — **before**
    peak normalization or mel. Shared by classifier and PANNs Stage-1 paths.
    """
    import librosa
    import noisereduce as nr

    global _infer_prev_input_above_mic_floor

    sr = CONFIG['sample_rate']
    n_samples = CONFIG['n_samples']

    y = waveform.copy()
    y64 = y.astype(np.float64)
    pre_rms = float(np.sqrt(np.mean(np.square(y64))))
    pk_in = float(np.max(np.abs(y64)))

    if bool(CONFIG.get('infer_block_input_near_silent', True)):
        ipk = float(CONFIG.get('infer_min_input_peak_abs', 1e-7))
        irms = float(CONFIG.get('infer_min_input_rms_abs', 1e-8))
        below = pk_in < ipk or pre_rms < irms
        if below:
            every = bool(CONFIG.get('infer_log_input_floor_every_cycle', False))
            if CONFIG.get('infer_log_skip_reason', True) and (
                every or _infer_prev_input_above_mic_floor
            ):
                print(
                    f'  ONNX: skip — input below mic floor '
                    f'(peak {pk_in:.3e} vs min {ipk:.1e}, rms {pre_rms:.3e} vs min {irms:.1e}; ALSA/capture)'
                )
            _infer_prev_input_above_mic_floor = False
            return None
        _infer_prev_input_above_mic_floor = True

    use_nr = bool(CONFIG.get('infer_use_noise_reduce', False))
    nr_floor = float(CONFIG.get('infer_noise_reduce_min_input_rms', 0.006))
    if use_nr and pre_rms >= nr_floor:
        snr = _estimate_snr(y)
        if snr <= 30.0:
            y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.8, stationary=True)

    do_trim = bool(CONFIG.get('infer_preprocess_trim', True))
    if do_trim:
        trim_db = float(CONFIG.get('infer_trim_top_db_preprocess', 40))
        y_before_trim = y
        y_trimmed, _ = librosa.effects.trim(y, top_db=trim_db)
        min_samples = max(256, int(sr * float(CONFIG.get('infer_trim_fallback_min_seconds', 0.35))))
        if len(y_trimmed) < min_samples:
            y = y_before_trim
        else:
            y = y_trimmed

        if CONFIG.get('infer_block_near_silent', True) and len(y) >= 256:
            peak_t = float(np.max(np.abs(y)))
            trms = float(np.sqrt(np.mean(np.square(y.astype(np.float64)))))
            pk_min = float(CONFIG.get('infer_min_trimmed_peak_abs', 0.02))
            rms_min = float(CONFIG.get('infer_min_trimmed_rms_abs', 0.026))
            if peak_t < pk_min or trms < rms_min:
                if CONFIG.get('infer_log_skip_reason', True):
                    print(
                        f"  ONNX: gate — near-silent after trim "
                        f"(peak {peak_t:.4f} < {pk_min} or rms {trms:.4f} < {rms_min}; "
                        f"capture RMS before preprocess {pre_rms:.6f}; "
                        f"tweak mic gain / mic_sox_final_gain_db or relax infer_min_trimmed_*; "
                        f"set infer_use_noise_reduce False + infer_trim_top_db_preprocess higher)"
                    )
                return None

        post_trim_duration = len(y) / sr
        min_keep_s = float(CONFIG.get('infer_post_trim_min_seconds', 0.5))
        if post_trim_duration < min_keep_s:
            if CONFIG.get('infer_log_skip_reason', True):
                print(
                    f"  ONNX: gate — only {post_trim_duration:.2f}s left after trim "
                    f"(need {min_keep_s}s; try infer_trim_top_db_preprocess higher = trim less aggressively)"
                )
            return None

    if len(y) < n_samples:
        pad_total = n_samples - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode='constant', constant_values=0)
    elif len(y) > n_samples:
        start = (len(y) - n_samples) // 2
        y = y[start:start + n_samples]

    return np.asarray(y, dtype=np.float32)


def waveform_to_classifier_spec_batch(waveform: np.ndarray) -> np.ndarray | None:
    """
    Shared preprocessor: raw capture → (1, 128, 155, 1) log-mel batch.

    Matches ``DeepInfantInference.predict`` steps before ONNX (mic floor, optional NR,
    trim gates, 80k pad/crop, peak norm). Returns ``None`` when predict would bail with
    no usable spectrogram (silent input / post-trim gates).

    Stage-1 PANNs AudioSet gate uses ``waveform_to_panns_gate_spec_batch`` instead
    (PANNs-aligned mel, no z-score).
    """
    y = _prep_waveform_window_for_inference(waveform)
    if y is None:
        return None

    y = y / (np.max(np.abs(y)) + 1e-8)
    y = np.clip(y.astype(np.float32), -1.0, 1.0)

    spec = compute_log_mel(y)
    return spec[np.newaxis, ...].astype(np.float32)


def waveform_to_panns_gate_spec_batch(waveform: np.ndarray) -> np.ndarray | None:
    """
    Preprocess for Stage-1 AudioSet ONNX only: same waveform gates as the 5-way classifier,
    then PANNs-style log-mel (see ``compute_log_mel_panns_audioset_gate``).

    Returns ``None`` under the same silence/trim gates as ``waveform_to_classifier_spec_batch``.
    """
    y = _prep_waveform_window_for_inference(waveform)
    if y is None:
        return None

    gain = float(CONFIG.get('stage1_panns_gate_input_gain', 1.0))
    y = np.clip(y.astype(np.float64) * gain, -1.0, 1.0).astype(np.float32)

    if bool(CONFIG.get('stage1_panns_gate_waveform_peak_norm', True)):
        y = y / (np.max(np.abs(y)) + 1e-8)
    y = np.clip(y.astype(np.float32), -1.0, 1.0)

    spec = compute_log_mel_panns_audioset_gate(y)
    return spec[np.newaxis, ...].astype(np.float32)


class DeepInfantInference:
    """ONNX Runtime inference engine for PhilCry."""

    def __init__(self, model_path=None):
        """
        Load ONNX model for CPU-only inference on RPi5.

        Args:
            model_path: Path to the ONNX model file.
        """
        if model_path is None:
            model_path = resolve_onnx_model_path()
        self.session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']  # RPi5 CPU only
        )
        _in0 = self.session.get_inputs()[0]
        self.input_name = _in0.name
        self.input_shape = _in0.shape
        print(f"  ONNX model loaded: {model_path}")
        print(f"  Input name: {self.input_name}")
        print(f"  Input shape: {self.input_shape}")
        if CONFIG.get('infer_apply_filipino_priors', False):
            e = float(CONFIG.get('infer_prior_exponent', 0.0))
            print(
                f"  Filipino priors on ambiguous softmax (exp={e}); "
                f"decisive ONNX outputs kept raw (see infer_prior_blend_only_if_*)"
            )

    def predict(self, waveform: np.ndarray) -> tuple:
        """
        Run inference on a raw captured audio waveform.

        Args:
            waveform: (80000,) float32 raw captured audio from I2S mic.
                      Already at 16kHz mono (steps 1-3 done by capture).

        Returns:
            tuple: (class_name: str, confidence: float)
                   Returns ('uncertain', max_prob) if confidence & margin gates fail.

        Pipeline:
            1. Input silence gate (skip ONNX if capture peak/RMS below mic floor)
            2. Preprocess steps 4-9 (noise reduce, trim, pad, norm) — all in RAM
            3. Compute log-mel spectrogram → (128, 155, 1)
            4. ONNX inference → (5,) probs → optional Filipino-train prevalence blend → renormalized
            5. Confidence / margin gates → class name or 'uncertain'

        No audio or spectrograms are written to the microSD card by this class.
        """
        spec_batch = waveform_to_classifier_spec_batch(waveform)
        if spec_batch is None:
            return 'uncertain', 0.0

        # Run ONNX inference → optional prevalence blend (matching Filipino train prevalence)
        raw_out = np.asarray(self.session.run(None, {self.input_name: spec_batch})[0][0], dtype=np.float64)
        probs = _maybe_apply_filipino_priors(raw_out)
        pred_idx = int(np.argmax(probs))
        max_prob = float(probs[pred_idx])
        sorted_probs = np.sort(probs)
        second_prob = float(sorted_probs[-2]) if len(sorted_probs) > 1 else 0.0
        margin = max_prob - second_prob

        thresh = float(CONFIG['confidence_threshold'])
        margin_hi = margin >= float(CONFIG.get('confidence_margin_min', 0.12))
        floor_ok = max_prob >= float(CONFIG.get('confidence_margin_floor_prob', 0.28))
        passes = max_prob >= thresh or (margin_hi and floor_ok)

        if not passes:
            return 'uncertain', max_prob
        return LABELS[pred_idx], max_prob


if __name__ == '__main__':
    print("Testing PhilCry ONNX inference...")
    try:
        engine = DeepInfantInference(resolve_onnx_model_path())
        dummy = np.random.randn(CONFIG['n_samples']).astype(np.float32)
        dummy = dummy / (np.abs(dummy).max() + 1e-8)
        label, conf = engine.predict(dummy)
        print(f"  Prediction: {label} ({conf:.4f})")
        print("  ✓ Inference OK")
    except Exception as e:
        print(f"  ✗ Inference failed: {e}")
