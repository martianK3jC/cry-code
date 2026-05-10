"""
PhilCry — Main Inference Loop (RPi5)
Continuous 24/7 inference loop. Wires audio capture, inference, and display.
Registered as a systemd service for auto-start on power-on.

Storage / privacy (microSD):
    This process does not write infant cry audio to the card. Each 5 s window lives
    only in RAM (``capture_audio`` → ``numpy`` float32), then the buffer is dropped
    at the end of the loop iteration (``finally`` below). There are no WAV paths,
    no prediction CSV/JSON logs, and no application-level persistence of confidence
    or labels. Optional ``print`` output may be captured by systemd/journald on the
    boot volume — see ``host_setup/philcry.service``.
"""

import fcntl
import os
import tempfile
import time

from audio_capture import capture_audio, capture_audio_peek, listen_meter_features
from inference import DeepInfantInference, resolve_onnx_model_path
from display import DeepInfantDisplay
from cry_gate import passes_cry_gate, ensure_stage1_panns_gate_ready
from config import CONFIG
from voicehat_alsa import maybe_voicehat_amixer_init

_LAST_LCD_CONSOLE_LINE: str | None = None
_STAGE1_PREV_GATE_OK = True
_philcry_lock_fh = None


def _acquire_philcry_singleton_lock():
    """
    Block a second PhilCry process from opening the same SPI/GPIO lines (avoids intermittent
    ``GPIO … not allocated`` / line-busy failures on Pi 5 + lgpio).
    """
    if not bool(CONFIG.get('philcry_singleton_lock', True)):
        return None
    raw = CONFIG.get('philcry_singleton_lock_path')
    path = (
        str(raw).strip()
        if isinstance(raw, str)
        else ''
    ) or os.path.join(tempfile.gettempdir(), 'philcry_singleton.lock')
    fh = open(path, 'w', encoding='utf-8')
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise SystemExit(
            f'PhilCry: lock busy ({path}); another instance is running or systemd started a duplicate — '
            'stop extra services/processes.'
        ) from e
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def run_listening_phase(display: DeepInfantDisplay, settle_s: float) -> None:
    """
    LISTENING UI: optional live level + peak Hz via short ``capture_audio_peek`` chunks,
    then static LISTENING before the main 5 s ``capture_audio`` window.
    """
    if not CONFIG.get('lcd_listen_meter_enabled', True):
        display.show_listening()
        if settle_s > 0.0:
            time.sleep(settle_s)
        return

    min_total = float(CONFIG.get('lcd_listen_meter_min_total_sec', 2.0))
    total = max(float(settle_s), min_total, 0.8)
    chunk = float(CONFIG.get('lcd_listen_meter_chunk_sec', 0.2))
    min_dt = float(CONFIG.get('lcd_listen_meter_min_ui_interval_sec', 0.1))
    t_end = time.monotonic() + total
    sr = int(CONFIG['sample_rate'])
    rep = int(CONFIG.get('lcd_listen_meter_lcd_display_repeat', 2))

    print(
        f'  LCD listen meter: {total:.1f}s (peek {chunk}s, display_repeat={rep})',
        flush=True,
    )

    # Immediate paint so TFT shows the meter layout before the first arecord/sd.rec (can block).
    display.show_listening_live(0.0, 0.0, mic_ok=True)

    while time.monotonic() < t_end:
        t0 = time.monotonic()
        try:
            y = capture_audio_peek(chunk)
            lev, pk = listen_meter_features(y, sr)
            display.show_listening_live(lev, pk, mic_ok=True)
        except Exception as e:
            print(f'  LCD listen meter peek failed: {e}', flush=True)
            try:
                display.show_listening_meter_error(str(e))
            except Exception:
                display.show_listening()
        elapsed = time.monotonic() - t0
        rem = max(0.0, min_dt - elapsed)
        if rem > 0:
            time.sleep(rem)

    display.show_listening()


def main(onnx_override: str | None = None):
    """Run the continuous inference loop."""
    global _LAST_LCD_CONSOLE_LINE
    global _STAGE1_PREV_GATE_OK
    global _philcry_lock_fh
    _philcry_lock_fh = _acquire_philcry_singleton_lock()
    maybe_voicehat_amixer_init(CONFIG)
    onnx_file = resolve_onnx_model_path(onnx_override)
    model = DeepInfantInference(onnx_file)
    display = DeepInfantDisplay()
    print(f"  Display: {'ILI9341 OK' if getattr(display, 'lcd_ready', False) else 'headless (no TFT — see init messages above)'}")

    display.show_splash()
    s1_on = CONFIG.get('stage1_cry_detection_enabled', True)
    s1_mode = str(CONFIG.get('stage1_mode', 'panns_audioset'))
    if s1_on:
        ensure_stage1_panns_gate_ready()
    print(
        f'PhilCry ready. (Stage 1 cry gate: {"ON" if s1_on else "OFF"}'
        f'{" — mode " + s1_mode if s1_on else ""})'
    )
    print('  Loop: LISTENING → settle → capture 5 s → ANALYZING → … next cycle.')
    settle_s = float(CONFIG.get('listening_settle_seconds', 0.0))

    while True:
        audio = None
        try:
            run_listening_phase(display, settle_s)

            audio = capture_audio()
            display.show_analyzing()

            if s1_on:
                gate_ok, cry_likeness = passes_cry_gate(audio)
                if not gate_ok:
                    if CONFIG.get('stage1_log_skip_every_cycle', False) or _STAGE1_PREV_GATE_OK:
                        print(f'  Stage 1: skip ONNX (cry-likeness={cry_likeness:.2f})')
                    _STAGE1_PREV_GATE_OK = False
                    display.show_gate_rejected(cry_likeness)
                    _LAST_LCD_CONSOLE_LINE = None
                    continue
                _STAGE1_PREV_GATE_OK = True

            label, confidence = model.predict(audio)
            if label == 'uncertain' and CONFIG.get('lcd_skip_uncertain_screen', False):
                if confidence <= 0.0:
                    print("  ONNX: uncertain (no signal — input below mic floor or clip quiet after gates)")
                else:
                    print(
                        f"  ONNX: uncertain ({confidence * 100:.0f}% top softmax) — "
                        f"lcd_skip_uncertain_screen=True hides TFT; set False in config to show UNCERTAIN screen"
                    )
                _LAST_LCD_CONSOLE_LINE = None
                continue

            lw = label.replace('_', '').upper()
            line = f'  LCD: {lw} {confidence * 100:.0f}%'
            sup = bool(CONFIG.get('lcd_log_suppress_repeat_identical', False))
            if not sup or line != _LAST_LCD_CONSOLE_LINE:
                print(line)
                _LAST_LCD_CONSOLE_LINE = line
            display.show_result(label, confidence)
            # Next iteration: LISTENING again, then settle, then NEW 5 s capture — no reused audio tail.
        except KeyboardInterrupt:
            print("\nPhilCry stopped by user.")
            break
        except Exception as e:
            print(f'Error: {e}')
            time.sleep(1.0)
            continue
        finally:
            # Discard RAM buffer; application does not persist cry audio to microSD.
            audio = None


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='PhilCry RPi inference loop')
    p.add_argument(
        '--onnx',
        dest='onnx',
        default=None,
        metavar='FILE',
        help='ONNX weights (e.g. philcry_phase2.onnx or philcry_final.onnx). '
        'Default: CONFIG onnx_filename, else file next to main.py.',
    )
    args = p.parse_args()
    main(onnx_override=args.onnx)
