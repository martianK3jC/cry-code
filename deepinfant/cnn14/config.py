"""
PhilCry — Single source of truth for all parameters
====================================================

What this file does
-------------------
Holds every shared setting (audio shape, class names, training phases, paths, Pi deployment
knobs) in one ``CONFIG`` dictionary used by all other ``cnn14`` modules and mirrored on the Pi.

Configure **this file first**. It feeds ``cnn14/`` training/export and is copied to
``rpi5/config.py`` for Pi inference — keep one coherent set of values here.

**Inside ``CONFIG``**, the sections appear in this order:

1. **Audio & spectrogram** — SR, clip length, mel/FFT.
2. **Model** — classes, backbone/head, dropout, ``label_map``.
3. **Training** — phase LR/epochs/patience, Phase 3 replay/sampler/checkpoint metric.
4. **Loss** — ``loss_class_weight_multipliers`` (on top of inverse-frequency CE weights).
5. **Splits** — ``split_donate_*_ratio`` for ``dataset.py``.
6. **Augmentation** — ``aug_*`` knobs used only in ``augment.py`` (training).
7. **ONNX export** — ``onnx_opset_version``.
8. **Deployment & Pi** — thresholds, ``onnx_filename``, TFT, mic, Filipino priors, …
9. **Paths** — ``project_root``, data/checkpoint/export dirs.

After edits that affect the Pi, copy this file (``export.py`` full deploy) or sync ``rpi5/config.py``.
"""

# All training/inference constants live in CONFIG below. Keys are read by name across
# cnn14/*.py and mirrored in rpi5/config.py — changing spec_shape or n_samples requires
# re-aligning preprocess.py, spectrogram.py, and re-exporting ONNX.

import os

# Project root is one level up from cnn14/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# CONFIG — one big dictionary of knobs (like a settings screen in an app).
#
# You do **not** need to understand every line to use the project. In simple terms:
#   • Numbers under “Audio / spectrogram” describe the 5-second clip and its “picture”.
#   • “Model” says how many cry types exist and their names.
#   • “Training” says how long each learning stage runs and how fast it learns.
#   • “Splits” says what percent of clips go to train vs validation vs test.
#   • “Augmentation” says how much we mess with clips during training only.
#   • “Deployment & Pi” is mostly for the Raspberry Pi: screen, microphone, thresholds.
#   • “Paths” tells Python where folders live on disk.
# ---------------------------------------------------------------------------

CONFIG = {
    # ── Audio ──────────────────────────────────────────────────────────
    # How many sound samples per second, how many seconds per clip, etc.
    'sample_rate':        16000,
    'clip_duration':      5.0,
    'n_samples':          80000,    # 16000 * 5
    # Pause after LISTENING is shown — next 5 s capture starts fresh (no overlap with UI/prior buffers).
    'listening_settle_seconds':  0.20,
    # Drop any dangling PortAudio stream before each sd.rec().
    'audio_stop_between_windows': True,

    # ── Spectrogram ───────────────────────────────────────────────────
    # How we turn the waveform into a heat-map image (FFT size, mel bands, picture size).
    'n_fft':              1024,
    'hop_length':         512,
    'n_mels':             128,
    'fmin':               0,
    'fmax':               8000,
    'spec_shape':         (128, 155, 1),

    # ── Model ─────────────────────────────────────────────────────────
    # Brain size + the five output categories (names must match your data folders).
    'n_classes':          5,
    'embed_dim':          2048,
    'head_hidden':        128,
    'dropout':            0.3,
    'label_map':          {
        'hungry':     0,
        'sleepy':     1,
        'burping':    2,
        'discomfort': 3,
        'belly_pain': 4,
    },

    # ── Training ──────────────────────────────────────────────────────
    # Phase 1/2/3 learning rates, how many passes, when to stop early, Filipino tuning options.
    'batch_size':         32,
    'seed':               42,
    'phase1_lr':          1e-3,
    'phase1_epochs':      20,
    'phase1_patience':    10,
    'phase2_lr':          1e-4,
    'phase2_epochs':      15,
    'phase2_patience':    10,
    # Phase 3: Filipino-first (deployment). Conservative LR; checkpoint = Filipino val macro-F1.
    # (Large LR / zero donate-replay can swing Donate behaviour or destabilise fine-tuning.)
    'phase3_lr':          2e-5,
    'phase3_epochs':      40,
    'phase3_patience':    12,
    'lr_reduce_patience': 5,
    'lr_reduce_factor':   0.5,
    'phase3_lr_reduce_patience': 3,
    # Phase 3: oversample minority Filipino classes each epoch (helps macro-F1 vs shuffle-only).
    'phase3_balanced_sampler': True,
    # Phase 3: ``num_draws_per_epoch ≈ multiplier × Filipino train rows`` (capped below).
    # Lower multiplier → fewer batches per epoch → faster wall-clock (less training per epoch).
    'phase3_epoch_size_multiplier': 6.0,
    'phase3_max_samples_per_epoch': 8192,
    # Small Donate replay limits catastrophic forgetting; keep default unless you accept Donate regress.
    'phase3_donate_replay_ratio': 0.12,
    # True: plain CrossEntropy in Phase 3 (``loss_class_weight_multipliers`` ignored there).
    # False: Filipino inverse-freq CE × ``loss_class_weight_multipliers`` (emphasize e.g. hungry).
    'phase3_cross_entropy_uniform_class_weights': False,

    # Joint checkpoint scoring (Filipino val vs donate val blend).
    # False: phase3_best tracks Filipino val macro-F1 only (real-life target corpus).
    # Set True + tune phase3_joint_lambda if you must protect donate val equally.
    'phase3_joint_checkpoint': False,
    # Used only when phase3_joint_checkpoint is True (Filipino weight in joint score).
    'phase3_joint_lambda': 0.78,
    # Use 'val_loss' if you prefer weighted-by-frequency validation loss.
    'phase3_checkpoint_metric': 'macro_f1',

    # ── Loss: per-class scale on inverse-freq CE (smote_embeddings / train phases that use weighted CE)
    # How much extra “punishment” for missing rare cry types (multipliers on top of auto weights).
    'loss_class_weight_multipliers': {
        'hungry':      1.0,
        'sleepy':      1.0,
        'burping':     1.0,
        'discomfort':  1.0,
        'belly_pain':  1.0,
    },

    # ── Donate stratified split (dataset.py); must sum to 1.0 ───────────────────────
    # 75% learn, 10% tune while learning, 15% final exam — see dataset.py.
    'split_donate_train_ratio': 0.75,
    'split_donate_val_ratio':   0.10,
    'split_donate_test_ratio':  0.15,

    # ── Online augmentation (augment.py) — stochastic; never used on val/test ────
    # Random distortions during training (probabilities and strengths).
    'aug_default_bg_noise_prob': 0.40,
    'aug_phase3_bg_noise_prob':  0.60,
    'aug_time_shift_prob':           0.40,
    'aug_time_shift_max_seconds':    0.2,
    'aug_pitch_shift_prob':          0.30,
    'aug_pitch_shift_semitones':     1.0,
    'aug_time_stretch_prob':         0.30,
    'aug_time_stretch_min_rate':    0.95,
    'aug_time_stretch_max_rate':    1.05,
    'aug_gaussian_noise_prob':       0.30,
    'aug_gaussian_snr_db_min':      30.0,
    'aug_gaussian_snr_db_max':      40.0,
    'aug_volume_prob':               0.40,
    'aug_volume_db_range':           2.0,
    'aug_bg_noise_snr_db_min':       5.0,
    'aug_bg_noise_snr_db_max':      20.0,

    # ── ONNX export (export.py) ───────────────────────────────────────────────────
    # File format version for the portable model shipped to the Pi.
    'onnx_opset_version': 17,

    # ── Deployment ────────────────────────────────────────────────────
    # Everything below is mainly for the live device: LCD, mic chain, “how sure must we be”, priors.
    'deploy_f1_threshold':    0.78,
    # ONNX: below this → 'uncertain'. Training/eval uses stricter sanity; Pi field tuning can go lower.
    'confidence_threshold':   0.30,
    # If max softmax is slightly below threshold but model clearly prefers one class, still label it.
    'confidence_margin_min':       0.10,   # (top_prob - second_prob) >= this
    'confidence_margin_floor_prob': 0.23, # and top_prob >= this
    # If ONNX says uncertain, skip TFT result (goes back to listening; no “fake” class frame).
    'lcd_skip_uncertain_screen':     False,
    'lcd_log_suppress_repeat_identical': False,
    # LISTENING (Pi TFT): short mic peeks → level bar + dominant frequency (not the 5 s ONNX clip).
    'lcd_listen_meter_enabled': True,
    # At least this many seconds of live meter before the main 5 s capture (also covers settle time).
    'lcd_listen_meter_min_total_sec': 2.0,
    # Duration of each peek (sounddevice). arecord path uses max(chunk, 0.25) internally.
    'lcd_listen_meter_chunk_sec': 0.2,
    # Throttle TFT updates so SPI stays stable.
    'lcd_listen_meter_min_ui_interval_sec': 0.1,
    # RMS at which the on-screen level bar hits full scale (~0.05–0.15 typical; tune for your mic).
    'lcd_listen_meter_level_ref_rms': 0.1,
    # Hz band for “peak frequency” display (infant cry energy mostly in here).
    'lcd_listen_meter_peak_band_hz': (120, 4000),
    # Push the same frame twice — helps some ILI9341 + diff_to_previous panels that skip partial updates.
    'lcd_listen_meter_lcd_display_repeat': 2,
    # RPi TFT splash before listening (seconds); display.show_splash — copied to rpi5/.
    'splash_duration_seconds': 3.0,
    # ── ILI9341 TFT (BCM) — keep in sync with ``deepinfant/rpi5/config.py`` (deploy copy).
    # SPI0 (port 0 / dev 0): MOSI=10 · SCLK=11. Try swapping gpio_dc/gpio_rst if image is nonsense (common vendor flip).
    # Reserve BCM18–20 for I2S mic — do not steal for TFT BL.
    'ili9341_spi_port': 0,
    'ili9341_spi_device': 0,
    'ili9341_gpio_dc': 25,
    'ili9341_gpio_rst': 24,
    'ili9341_hw_width': 320,
    'ili9341_hw_height': 240,
    # LCD_SPEC.txt: chip 320×240, rotate=0, portrait upright via PIL transpose on 240×320 canvas (display.py).
    'ili9341_rotate': 0,
    'ili9341_bgr': True,
    # luma backlight GPIO18 conflicts with PhilCry I2S mic GPIO18 → default software BL off (use HW/jumper BL).
    'ili9341_software_backlight': False,
    'ili9341_gpio_light':        18,
    'ili9341_backlight_active_low': False,
    # LCD_SPEC: 500 kHz (snapped in display.py). Lower if wiring is noisy.
    'ili9341_spi_bus_speed_hz':  500_000,
    'ili9341_spi_transfer_size':   256,
    'ili9341_reset_hold_s':        0.15,
    'ili9341_reset_release_s':      0.15,
    'ili9341_spi_mode':            None,
    'ili9341_gpio_cs':             None,
    'ili9341_h_offset': 0,
    'ili9341_v_offset': 2,
    'ili9341_full_framebuffer': False,
    # False → display.py uses full_frame() instead of diff_to_previous() (Pi field: less strip/jitter).
    'ili9341_diff_to_previous': False,
    'ili9341_init_visual':       'off',
    'ili9341_init_chroma_ms':    (175, 220, 195),
    'ili9341_init_white_flash_ms': 450,
    'ili9341_force_headless': False,
    'ili9341_portrait_compose': True,
    'ili9341_portrait_w': 240,
    'ili9341_portrait_h': 320,
    # RPi Stage-1 cry gate (copied to rpi5/ with export).
    # ``panns_audioset``: ONNX from ``cnn14/export_panns_cry_gate.py`` (PANNs fc_audioset, AudioSet classes).
    # ``heuristic``: legacy RMS / band-energy gate. If PANNs ONNX is missing, auto-fallback + one-time log.
    # Pi logic lives in ``rpi5/stage1_panns_audioset.py`` (not ``main.py`` / ``display.py``).
    'stage1_cry_detection_enabled': True,
    'stage1_mode':                  'panns_audioset',
    # Sidecar next to main.py. Default: baby cry + crying/sobbing (export must match ``stage1_panns_export_indices``).
    # Legacy 23-only gate: set to ``panns_baby_cry_gate.onnx`` and export with ``--indices 23``.
    'stage1_panns_onnx_filename':   'panns_stage1_baby_so_gate.onnx',
    # AudioSet rows for ``export_panns_cry_gate.py`` / ``export.py --export-panns-cry-gate`` (order = ONNX output channels).
    'stage1_panns_export_indices': (22, 23),
    # How to combine exported sigmoids when ONNX outputs multiple indices (e.g. 22+23): max | mean.
    'stage1_panns_aggregate':       'max',
    # Stage-1 mel: PANNs AudioSet expects log-power mel like Kong (~fmin≥50 Hz), **no** classifier z-score.
    # RPi ONNX feed path: ``waveform_to_panns_gate_spec_batch`` + ``compute_log_mel_panns_audioset_gate``.
    'stage1_panns_gate_fmin':       50.0,
    'stage1_panns_gate_fmax':       8000.0,
    'stage1_panns_gate_log_amin':   1e-10,
    'stage1_panns_gate_waveform_peak_norm': True,
    'stage1_panns_gate_input_gain': 1.0,
    # Tune per room/mic; AudioSet tagging scores are not calibrated probabilities.
    'stage1_panns_min_prob':        0.38,
    # True: exit at startup if PANNs ONNX missing (recommended — avoids silent heuristic Stage 1).
    'stage1_panns_require_onnx':    True,
    # True: only if you accept legacy RMS/band gate when ONNX is missing or fails.
    'stage1_panns_fallback_to_heuristic': False,
    'stage1_log_panns_errors':      True,
    'stage1_trim_top_db':           48,
    'stage1_min_voiced_seconds':    0.45,
    'stage1_frame_ms':             30,
    'stage1_frame_hop_ms':         10,
    'stage1_min_dynamic_range_db': 12.0,
    'stage1_cry_band_hz':          (250, 2200),
    'stage1_min_band_energy_ratio': 0.28,
    'stage1_alt_pass_min_band_ratio': 0.39,
    'stage1_alt_pass_min_rms':       0.086,
    # Absolute loudness gates (waveform float32 [-1,1]); reject quiet rooms / silence before ONNX.
    # Tune down if faint cries reject; tune up if low noise still trips the model.
    'stage1_min_peak_abs':           0.036,
    'stage1_min_trimmed_rms':        0.030,
    # Require composite cry-likeness before ONNX even if RMS/band thresholds passed (blocks quiet room tone).
    'stage1_min_cry_likeness_to_pass': 0.42,
    # ONNX firewall: silence must not reach peak normalization (junk spectrograms).
    'infer_block_near_silent':       True,
    'infer_trim_top_db_preprocess':  52,
    'infer_min_trimmed_peak_abs':    0.012,
    'infer_min_trimmed_rms_abs':     0.016,
    'infer_post_trim_min_seconds':   0.35,
    'infer_log_skip_reason':         True,
    # Blend ONNX softmax toward Filipino train prevalence [hungry…belly_pain] (ambiguous → discomfort/hungrier mix).
    'infer_apply_filipino_priors':   True,
    # 0 leaves softmax unchanged inside the blend; ~0.35 nudges ambiguity without crushing rare classes.
    'infer_prior_exponent':         0.34,
    # Only when raw ONNX is BOTH flat (top−2nd < gap) AND peaked < top — else keep raw (belly_pain can win).
    'infer_prior_blend_only_if_top_two_gap_below':   0.16,
    'infer_prior_blend_only_if_max_prob_below':     0.48,
    # True = old behavior (prior on every window).
    'infer_prior_blend_always':     False,
    # Filipino train.csv label counts → priors index = label_map ids (hungry…belly_pain).
    # Recompute after changing splits: hunger 241 ; sleepy 116 ; burp 42 ; discomfort 463 ; belly 87 /949.
    'infer_filipino_train_prior': (
        241 / 949, 116 / 949, 42 / 949, 463 / 949, 87 / 949,
    ),
    # ONNX / Pi weights (see evaluate export_checkpoint_policy docs).
    'export_checkpoint_policy': 'filipino_phase3',
    # RPi ONNX path (``export.deploy_to_rpi5`` copies this file to ``rpi5/config.py``).
    'onnx_filename': '/home/rpi5/PhilCry/models/philcry_final.onnx',
    # PortAudio device index for sounddevice (see ``python -m sounddevice``). None = default.
    'audio_input_device': None,
    'audio_capture_channels': 2,
    'audio_arecord_channels': 2,
    'audio_allow_native_sr_resample': True,
    # MIC_SPEC.txt: Pi + Google Voice HAT → ``arecord_sox`` (needs sox + alsa-utils).
    'audio_capture_backend': 'arecord_sox',
    'arecord_device': 'hw:CARD=sndrpigooglevoi,DEV=0',
    'arecord_format': 'S32_LE',
    'arecord_rate': 48000,
    'mic_sox_highpass_hz': 200,
    'mic_sox_lowpass_hz': 9000,
    'mic_sox_compand': '0.05,0.2',
    'mic_sox_compand_transfer': '-90,-90,-60,-28,-12,-3',
    'mic_sox_final_gain_db': 60.0,
    # Extras (defaults also in ``audio_capture.py``) — keep for Voice HAT + silent recovery on the Pi.
    'voicehat_amixer_init': True,
    'audio_arecord_skip_sox': False,
    'audio_arecord_use_raw': False,
    'audio_arecord_auto_ch_fallback': True,
    'audio_arecord_auto_format_fallback': True,
    'audio_arecord_silent_recovery': True,
    'audio_arecord_recovery_plughw_hw_swap': True,
    'audio_arecord_silent_retries': 4,
    'audio_arecord_silent_retry_delay_sec': 0.08,
    'audio_arecord_verbose_retry_log': False,
    'audio_arecord_extra_args': [],
    'audio_arecord_voicehat_prefer_stereo': True,
    'audio_arecord_voicehat_plughw_before_hw': True,
    'audio_arecord_stereo_downmix': 'louder',
    'audio_log_capture_levels': True,
    'audio_capture_linear_gain': 1.0,

    # ── RPi deployment / privacy (microSD) ────────────────────────────
    # Default PhilCry on Pi: capture → classify → show LCD → discard buffer in RAM.
    # This codebase does not save cry WAVs, prediction logs, or confidence history
    # to the card. ``print`` output under systemd may still be written to the journal
    # on the boot device — configure journald or StandardOutput= if you need null.

    # ── Paths (relative to project root) ──────────────────────────────
    # Where raw audio, processed clips, weights, and exports live on your computer.
    'project_root':           _PROJECT_ROOT,
    'raw_donate_dir':         os.path.join(_PROJECT_ROOT, 'data', 'raw', 'donate_a_cry'),
    # Filipino recordings (nested Google Drive–style folders OK; see preprocess.discover_labeled_wav_paths)
    'raw_filipino_dir':       os.path.join(_PROJECT_ROOT, 'data', 'raw', 'filipino_cries'),
    'processed_donate_dir':   os.path.join(_PROJECT_ROOT, 'data', 'processed', 'donate_a_cry'),
    'processed_filipino_dir': os.path.join(_PROJECT_ROOT, 'data', 'processed', 'filipino_cries'),
    'splits_dir':             os.path.join(_PROJECT_ROOT, 'data', 'splits'),
    'background_noise_dir':   os.path.join(_PROJECT_ROOT, 'background_noise'),
    'checkpoints_dir':        os.path.join(_PROJECT_ROOT, 'checkpoints'),
    'export_dir':             os.path.join(_PROJECT_ROOT, 'export'),
    # Domain/age evaluation outputs (also run by run_pipeline.py).
    'eval_study_dir':         os.path.join(_PROJECT_ROOT, 'eval_study'),
}

# Reverse label map for inference
LABEL_NAMES = {v: k for k, v in CONFIG['label_map'].items()}


if __name__ == '__main__':
    print(f"Config loaded: {len(CONFIG)} keys")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")
