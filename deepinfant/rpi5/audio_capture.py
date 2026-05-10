"""
PhilCry — Audio Capture (RPi5)

Primary Pi path (``MIC_SPEC.txt``): ``arecord`` → temporary ``raw.wav`` → locked ``sox`` chain
→ ``final.wav`` (deleted immediately); waveform loaded at CONFIG ``sample_rate`` as float32.
Uses ephemeral temp files only — nothing retained on the microSD card.

Fallback (``audio_capture_backend`` ``sounddevice``): PortAudio ``sd.rec`` + optional resample;
no WAV files.
"""

import os
import shutil
import struct
import subprocess
import tempfile
import time

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from config import CONFIG
from voicehat_alsa import apply_voicehat_capture_mixer_tweaks, looks_like_voicehat_device


def _effective_arecord_channel_count() -> int:
    """
    Google Voice HAT often reports success with ``-c 1`` but feeds all-zero PCM; stereo ``-c 2``
    carries the active ADC channel. When ``audio_arecord_voicehat_prefer_stereo`` is True we never
    go below 2 channels for Voice-HAT-named devices (still downmixed to mono in software).
    """
    ach = max(1, int(CONFIG.get('audio_arecord_channels', 1)))
    if bool(CONFIG.get('audio_arecord_voicehat_prefer_stereo', True)) and looks_like_voicehat_device(CONFIG):
        ach = max(ach, 2)
    return ach

_logged_input_device = False
_logged_resample_fallback = False
_logged_arecord = False
_logged_arecord_silent_hints = False
_logged_arecord_ch_fallback = False
_logged_arecord_fmt_fallback = False
_logged_wav_sf_fallback = False
_logged_silent_recovery = False


def _trim_or_pad_capture(y: np.ndarray, n_samples: int) -> np.ndarray:
    if len(y) >= n_samples:
        return y[:n_samples].copy()
    return np.pad(y, (0, max(0, n_samples - len(y))), mode='constant').astype(np.float32)


def _arecord_bytes_per_sample(fmt: str) -> int:
    u = fmt.upper()
    if 'S32' in u or '32' in u:
        return 4
    if 'S24' in u:
        return 3
    return 2


def _sox_raw_file_type(fmt: str) -> str:
    """SoX ``-t`` for headerless PCM matching ALSA ``arecord -f``."""
    u = fmt.upper()
    if 'S32' in u or ('S' in u and '32' in u):
        return 's32'
    if 'S24' in u:
        return 's24'
    return 's16'


def _stderr_arecord_wants_stereo(err: str) -> bool:
    e = (err or '').lower()
    return 'channels count non available' in e


def _stderr_arecord_wants_s32_le(err: str) -> bool:
    """``arecord`` prints ``Sample format non available`` plus ``- S32_LE``."""
    e = (err or '').lower()
    return 'sample format non available' in e and 's32' in e


def _downmix_interleaved_float(x_nc: np.ndarray) -> np.ndarray:
    """Interleaved multi-channel frames ``(n_frames, n_ch)`` → mono float."""
    x_nc = np.asarray(x_nc, dtype=np.float64)
    if x_nc.ndim != 2:
        return x_nc.reshape(-1)
    if x_nc.shape[1] == 1:
        return x_nc.reshape(-1)
    if x_nc.shape[1] > 2:
        return np.mean(x_nc, axis=1)
    mode = str(CONFIG.get('audio_arecord_stereo_downmix', 'louder')).lower().strip()
    if mode in ('louder', 'max_abs', 'pick'):
        a0, a1 = x_nc[:, 0], x_nc[:, 1]
        return np.where(np.abs(a0) >= np.abs(a1), a0, a1)
    if mode in ('left', 'first', 'ch0'):
        return x_nc[:, 0].copy()
    if mode in ('right', 'second', 'ch1'):
        return x_nc[:, 1].copy()
    return np.mean(x_nc, axis=1)


def _wav_probe_pcm_body(path: str) -> dict | None:
    """
    Scan WAV ``data`` chunk and report raw PCM stats without full decode path.

    Used to distinguish **true ALSA silence** (body max ≈ 0) from decode mismatches.
    """
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'RIFF':
                return None
            f.read(4)
            if f.read(4) != b'WAVE':
                return None
            sr = None
            n_ch = 1
            bps = None
            audio_fmt = None
            raw_data = None
            fmt_blob: bytes | None = None
            while True:
                cid = f.read(4)
                if len(cid) != 4:
                    break
                sz_b = f.read(4)
                if len(sz_b) != 4:
                    break
                sz = struct.unpack('<I', sz_b)[0]
                pos = f.tell()
                if cid == b'fmt ':
                    fmt_blob = f.read(sz)
                    if len(fmt_blob) >= 16:
                        audio_fmt, n_ch, sr, _br, _ba, bps = struct.unpack('<HHIIHH', fmt_blob[:16])
                elif cid == b'data':
                    raw_data = f.read(sz)
                    break
                else:
                    f.seek(pos + sz + (sz & 1))
        if raw_data is None or not raw_data or bps is None:
            return None
        nbytes = max(1, int(bps) // 8)
        out: dict = {'n_ch_fmt': int(n_ch), 'sr': int(sr or 0), 'nbytes': nbytes, 'data_bytes': len(raw_data)}
        if nbytes == 4:
            nb = len(raw_data) // 4
            arr = np.frombuffer(raw_data[: nb * 4], dtype='<i4')
            out['abs_max'] = int(np.max(np.abs(arr))) if arr.size else 0
            if n_ch >= 1 and arr.size >= n_ch and arr.size % n_ch == 0:
                xf = arr.astype(np.float64).reshape(-1, n_ch) / 2147483648.0
                out['rms_ch'] = [float(np.sqrt(np.mean(xf[:, c] ** 2))) for c in range(int(n_ch))]
        elif nbytes == 2:
            nb = len(raw_data) // 2
            arr = np.frombuffer(raw_data[: nb * 2], dtype='<i2')
            out['abs_max'] = int(np.max(np.abs(arr))) if arr.size else 0
            if n_ch >= 1 and arr.size >= n_ch and arr.size % n_ch == 0:
                xf = arr.astype(np.float64).reshape(-1, n_ch) / 32768.0
                out['rms_ch'] = [float(np.sqrt(np.mean(xf[:, c] ** 2))) for c in range(int(n_ch))]
        else:
            out['abs_max'] = -1
        return out
    except Exception:
        return None


def _wav_read_mono_normalized(path: str) -> tuple[np.ndarray | None, int | None]:
    """
    Parse WAV PCM/IEEE-float manually — ALSA ``arecord -t wav`` + S32_LE often decodes as all zeros in libsndfile.
    Handles WAVE_FORMAT_PCM (1), IEEE float (3), and WAVE_FORMAT_EXTENSIBLE (0xFFFE) with PCM/float SubFormat.
    Returns (mono float32 in ~[-1, 1], samplerate) or (None, None).
    """
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'RIFF':
                return None, None
            f.read(4)
            if f.read(4) != b'WAVE':
                return None, None
            sr = None
            n_ch = 1
            bps = None
            audio_fmt = None
            raw_data = None
            fmt_blob: bytes | None = None
            while True:
                cid = f.read(4)
                if len(cid) != 4:
                    break
                sz_b = f.read(4)
                if len(sz_b) != 4:
                    break
                sz = struct.unpack('<I', sz_b)[0]
                pos = f.tell()
                if cid == b'fmt ':
                    fmt_blob = f.read(sz)
                    if len(fmt_blob) < 16:
                        return None, None
                    audio_fmt, n_ch, sr, _br, _ba, bps = struct.unpack('<HHIIHH', fmt_blob[:16])
                elif cid == b'data':
                    raw_data = f.read(sz)
                    break
                else:
                    f.seek(pos + sz + (sz & 1))
            if raw_data is None or sr is None or bps is None or audio_fmt is None or fmt_blob is None:
                return None, None

            nbytes = max(1, int(bps) // 8)
            sub_dword: int | None = None
            if audio_fmt == 0xFFFE:
                if len(fmt_blob) < 28:
                    return None, None
                sub_dword = struct.unpack('<I', fmt_blob[24:28])[0]

            is_ieee_float = audio_fmt == 3 or (audio_fmt == 0xFFFE and sub_dword == 3)
            is_pcm_int = audio_fmt == 1 or (audio_fmt == 0xFFFE and sub_dword == 1)

            if audio_fmt == 0xFFFE and sub_dword not in (1, 3):
                return None, None

            if is_ieee_float and nbytes == 4:
                xf = np.frombuffer(raw_data, dtype='<f4').astype(np.float64)
                if n_ch > 1:
                    xf = _downmix_interleaved_float(xf.reshape(-1, n_ch))
                return np.clip(xf.astype(np.float32), -1.0, 1.0), int(sr)

            if not is_pcm_int:
                return None, None

            if nbytes == 4:
                pcm = np.frombuffer(raw_data, dtype='<i4').astype(np.float64)
                xf = pcm / 2147483648.0
            elif nbytes == 2:
                pcm = np.frombuffer(raw_data, dtype='<i2').astype(np.float64)
                xf = pcm / 32768.0
            elif nbytes == 3:
                nb = len(raw_data) // 3
                b = np.frombuffer(raw_data[: nb * 3], dtype=np.uint8).reshape(-1, 3)
                pcm = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
                pcm = np.where(pcm & 0x800000, pcm - 0x1000000, pcm)
                xf = pcm.astype(np.float64) / 8388608.0
            else:
                return None, None

            if n_ch > 1:
                xf = _downmix_interleaved_float(xf.reshape(-1, n_ch))
            return np.clip(xf.astype(np.float32), -1.0, 1.0), int(sr)
    except Exception:
        return None, None


def _load_wav_mono_resampled(path: str, sr_target: int) -> np.ndarray:
    """WAV → mono float32 in [-1, 1], resample to ``sr_target``."""
    global _logged_wav_sf_fallback
    manual, sr_native = _wav_read_mono_normalized(path)
    probe = _wav_probe_pcm_body(path)

    use_manual = manual is not None and manual.size > 0
    max_manual = float(np.max(np.abs(manual))) if use_manual else 0.0
    probe_max = int(probe.get('abs_max', -1)) if probe else -1
    nbytes_p = int(probe.get('nbytes', 0)) if probe else 0
    mismatch = nbytes_p == 4 and probe_max > 32 and max_manual < 1e-12

    if use_manual and not mismatch:
        data = manual.astype(np.float64)
    else:
        if mismatch and not _logged_wav_sf_fallback and CONFIG.get('audio_log_capture_levels', True):
            print(
                f'  WAV decode: manual path ~silent but PCM int32 abs_max={probe_max} — '
                f're-reading via libsndfile.'
            )
            _logged_wav_sf_fallback = True
        data, sr_native = sf.read(path, always_2d=False)
        if data.ndim > 1:
            data = _downmix_interleaved_float(np.asarray(data, dtype=np.float64))
        else:
            data = np.asarray(data, dtype=np.float64)
    if data.size == 0:
        return np.zeros(0, dtype=np.float32)
    if abs(float(sr_native) - float(sr_target)) > 0.5:
        data = librosa.resample(data, orig_sr=float(sr_native), target_sr=float(sr_target), res_type='kaiser_fast')
    return np.clip(data.astype(np.float32), -1.0, 1.0)


def _load_raw_pcm_resampled(path: str, sr_native: int, sr_target: int, fmt: str, n_ch: int) -> np.ndarray:
    """Headerless ALSA ``arecord -t raw`` → mono float ~[-1, 1], resample to ``sr_target``."""
    blob = np.fromfile(path, dtype=np.uint8)
    u = fmt.upper()
    if 'S32' in u or ('S' in u and '32' in u):
        bs = 4 * n_ch
        nfrm = len(blob) // bs
        pcm = np.frombuffer(blob[: nfrm * bs], dtype='<i4').reshape(-1, n_ch).astype(np.float64)
        xf_nc = pcm / 2147483648.0
        xf = _downmix_interleaved_float(xf_nc)
    elif 'S16' in u:
        bs = 2 * n_ch
        nfrm = len(blob) // bs
        pcm = np.frombuffer(blob[: nfrm * bs], dtype='<i2').reshape(-1, n_ch).astype(np.float64)
        xf_nc = pcm / 32768.0
        xf = _downmix_interleaved_float(xf_nc)
    elif 'S24' in u:
        bs = 3 * n_ch
        nfrm = len(blob) // bs
        body = blob[: nfrm * bs].reshape(-1, 3 * n_ch)
        pcm = np.empty((nfrm, n_ch), dtype=np.float64)
        for c in range(n_ch):
            sl = body[:, c * 3 : (c + 1) * 3]
            v = (
                sl[:, 0].astype(np.int32)
                | (sl[:, 1].astype(np.int32) << 8)
                | (sl[:, 2].astype(np.int32) << 16)
            )
            v = np.where(v & 0x800000, v - 0x1000000, v)
            pcm[:, c] = v.astype(np.float64)
        xf_nc = pcm / 8388608.0
        xf = _downmix_interleaved_float(xf_nc)
    else:
        raise OSError(f'Unsupported ``arecord_format`` for raw capture: {fmt!r} (use S16_LE / S24_LE / S32_LE)')
    xf = np.clip(xf.astype(np.float32), -1.0, 1.0)
    if xf.size == 0:
        return xf
    if abs(float(sr_native) - float(sr_target)) > 0.5:
        xf = librosa.resample(
            xf.astype(np.float64),
            orig_sr=float(sr_native),
            target_sr=float(sr_target),
            res_type='kaiser_fast',
        )
        xf = np.clip(xf.astype(np.float32), -1.0, 1.0)
    return xf


def _raw_probe_pcm_body(path: str, fmt: str, n_ch: int) -> dict | None:
    """Per-channel int stats on headerless ALSA raw (mirrors ``_wav_probe_pcm_body`` for WAV)."""
    try:
        blob = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    u = fmt.upper()
    if 'S32' in u or ('S' in u and '32' in u):
        bs = 4 * n_ch
        nfrm = len(blob) // bs
        raw = blob[: nfrm * bs]
        if not raw.size:
            return None
        arr = np.frombuffer(raw, dtype='<i4').reshape(-1, n_ch)
        abs_ch = [int(np.max(np.abs(arr[:, c]))) for c in range(n_ch)]
        rms_ch = [
            float(np.sqrt(np.mean((arr[:, c].astype(np.float64) / 2147483648.0) ** 2)))
            for c in range(n_ch)
        ]
        return {'nbytes': 4, 'n_ch_fmt': n_ch, 'data_bytes': int(raw.size), 'abs_max_per_ch': abs_ch, 'rms_ch': rms_ch}
    if 'S16' in u:
        bs = 2 * n_ch
        nfrm = len(blob) // bs
        raw = blob[: nfrm * bs]
        if not raw.size:
            return None
        arr = np.frombuffer(raw, dtype='<i2').reshape(-1, n_ch)
        abs_ch = [int(np.max(np.abs(arr[:, c]))) for c in range(n_ch)]
        rms_ch = [
            float(np.sqrt(np.mean((arr[:, c].astype(np.float64) / 32768.0) ** 2)))
            for c in range(n_ch)
        ]
        return {'nbytes': 2, 'n_ch_fmt': n_ch, 'data_bytes': int(raw.size), 'abs_max_per_ch': abs_ch, 'rms_ch': rms_ch}
    return None


def _voicehat_hw_plughw_counterpart(dev: str) -> str | None:
    d = dev.strip()
    lo = d.lower()
    if 'sndrpigooglevoi' not in lo and 'googlevoicehat' not in lo and 'voicehat' not in lo:
        return None
    if ':' not in d:
        return None
    pref, rest = d.split(':', 1)
    pl = pref.lower()
    if pl == 'plughw':
        return f'hw:{rest}'
    if pl == 'hw':
        return f'plughw:{rest}'
    return None


def _dedupe_ordered_device_chain(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in seq:
        s = x.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _voicehat_related_device(dev: str) -> bool:
    x = dev.lower()
    return 'sndrpigooglevoi' in x or 'googlevoicehat' in x or 'voicehat' in x


def _silent_recovery_devices(primary: str) -> list[str]:
    if not bool(CONFIG.get('audio_arecord_silent_recovery', True)):
        return []
    if CONFIG.get('audio_capture_backend') != 'arecord_sox':
        return []
    cand: list[str] = []
    alt = _voicehat_hw_plughw_counterpart(primary)
    if alt and bool(CONFIG.get('audio_arecord_recovery_plughw_hw_swap', True)):
        cand.append(alt.strip())
    extra = CONFIG.get('audio_arecord_recovery_extra_devices')
    if isinstance(extra, (list, tuple)):
        for x in extra:
            s = str(x).strip()
            if s and s != primary.strip() and s not in cand:
                cand.append(s)
    return cand


def _arecord_until_ok(
    raw_path: str,
    *,
    device: str,
    rec_typ: str,
    dur_sec: float,
    rate: int,
    ach: int,
    fmt: str,
    auto_ch: bool,
    auto_fmt: bool,
) -> tuple[subprocess.CompletedProcess, int, str]:
    """Run ``arecord`` until success or raise; optionally bump channels / format based on ALSA stderr."""
    global _logged_arecord_ch_fallback
    global _logged_arecord_fmt_fallback

    ach_effective = ach
    fmt_effective = str(fmt)
    r_rec: subprocess.CompletedProcess | None = None
    for _attempt in range(6):
        rec_cmd = [
            'arecord',
            '-t',
            rec_typ,
            '-D',
            device,
            '-f',
            fmt_effective,
            '-r',
            str(rate),
            '-c',
            str(ach_effective),
        ]
        extra = CONFIG.get('audio_arecord_extra_args')
        if isinstance(extra, (list, tuple)):
            for chunk in extra:
                s = str(chunk).strip()
                if s:
                    rec_cmd.append(s)
        rec_cmd.extend(['-d', str(max(1, int(round(float(dur_sec))))), raw_path])
        r_rec = subprocess.run(
            rec_cmd, capture_output=True, text=True, timeout=float(max(1.0, dur_sec)) + 30.0
        )
        if r_rec.returncode == 0:
            break
        err = (r_rec.stderr or r_rec.stdout or '').strip()
        progressed = False
        if auto_ch and ach_effective == 1 and _stderr_arecord_wants_stereo(err):
            if not _logged_arecord_ch_fallback:
                print(
                    '  Audio capture: ALSA rejected mono (`Channels count non available`) — '
                    'retrying with ``-c 2`` (Voice HAT ``hw:`` HiFi devices often expose stereo only).'
                )
                _logged_arecord_ch_fallback = True
            ach_effective = 2
            progressed = True
        elif auto_fmt and fmt_effective.upper() != 'S32_LE' and _stderr_arecord_wants_s32_le(err):
            if not _logged_arecord_fmt_fallback:
                print(
                    '  Audio capture: ALSA rejected sample format — retrying with ``S32_LE`` '
                    '(Voice HAT hardware PCM is typically S32_LE only).'
                )
                _logged_arecord_fmt_fallback = True
            fmt_effective = 'S32_LE'
            progressed = True
        if progressed:
            continue
        raise OSError(f'arecord failed (exit {r_rec.returncode}): {err}')
    assert r_rec is not None
    return r_rec, ach_effective, fmt_effective


def _maybe_print_arecord_silent_hints(rr: float, fr: float, gr: float, rec_stderr: str | None) -> None:
    global _logged_arecord_silent_hints
    if rr > 1e-9 or fr > 1e-9 or gr > 1e-9:
        return
    if _logged_arecord_silent_hints:
        return
    _logged_arecord_silent_hints = True
    se = (rec_stderr or '').strip()
    if se:
        print(f'  arecord stderr (once): {se[:480]}')
    print(
        '  Hint (once): PCM decoded as all zeros — usually ALSA capture/mute/device.\n'
        '    • ``dtoverlay=googlevoicehat-soundcard`` + I2S in ``/boot/firmware/config.txt`` if the card '
        'is missing from ``arecord -l``.\n'
        '    • ``alsamixer`` → unmute capture / raise Mic capture volume.\n'
        '    • ``arecord -l`` / ``arecord -L`` — confirm ``arecord_device`` matches the Voice HAT.\n'
        '    • PhilCry retries ``hw:`` ⇄ ``plughw:`` Voice HAT devices when RMS stays ~0 '
        '(``audio_arecord_silent_recovery``).\n'
        '    • PhilCry auto-retries ``-c 2`` when ALSA says mono channels are unavailable, and ``S32_LE`` when needed.\n'
        '    • With ``audio_arecord_voicehat_prefer_stereo=True`` (default), Voice HAT ALSA always uses at least ``-c 2`` '
        'even if ``audio_arecord_channels`` is 1 — mono ``-c 1`` often returns all-zero PCM on this HAT.\n'
        '    • Try ``arecord_format``: ``S16_LE`` only on ``plughw`` — ``hw`` Voice HAT is usually ``S32_LE`` only.\n'
        '    • CONFIG ``audio_arecord_use_raw``: True bypasses WAV headers (SoX gets explicit PCM type).\n'
        '    • Shell test: ``timeout 3 arecord … -t wav /tmp/t.wav`` — listen through headphones or check '
        'peak meter with ``alsamixer`` while recording; silent WAV bodies stay ``00`` in ``hexdump``.'
    )


def _rms_peak(x: np.ndarray) -> tuple[float, float]:
    if x.size == 0:
        return 0.0, 0.0
    xp = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(xp * xp))), float(np.max(np.abs(xp)))


def _apply_linear_gain(y: np.ndarray) -> np.ndarray:
    """Digital gain for very quiet Voice HAT captures (after float normalization)."""
    g = float(CONFIG.get('audio_capture_linear_gain', 1.0))
    if abs(g - 1.0) < 1e-9:
        return np.asarray(y, dtype=np.float32)
    return np.clip(np.asarray(y, dtype=np.float64) * g, -1.0, 1.0).astype(np.float32)


def _input_device_index():
    dev = CONFIG.get('audio_input_device')
    return dev if dev is not None else sd.default.device[0]


def _capture_arecord_sox() -> np.ndarray:
    """
    Google Voice HAT: ALSA ``arecord`` → SoX chain → mono float32 @ CONFIG ``sample_rate``.

    ALSA quirks handled automatically when enabled in CONFIG: retry ``-c 2`` if mono is rejected,
    retry ``S32_LE`` if the requested sample format is rejected (common on ``hw:`` Voice HAT PCM).
    """
    global _logged_arecord
    n_samples = CONFIG['n_samples']
    sr_target = CONFIG['sample_rate']
    clip_dur = float(CONFIG['clip_duration'])
    device = CONFIG.get('arecord_device', 'plughw:CARD=sndrpigooglevoi,DEV=0')
    fmt = CONFIG.get('arecord_format', 'S32_LE')
    rate = int(CONFIG.get('arecord_rate', 48000))
    use_raw = bool(CONFIG.get('audio_arecord_use_raw', False))
    ach = _effective_arecord_channel_count()

    for exe in ('arecord', 'sox'):
        if shutil.which(exe) is None:
            raise OSError(
                f'MIC_SPEC capture requires `{exe}` on PATH — install: sudo apt install alsa-utils sox'
            )

    dur_sec = max(1, int(round(clip_dur)))

    raw_suffix = '.raw' if use_raw else '.wav'
    fd_r, raw_path = tempfile.mkstemp(suffix=raw_suffix, prefix='philcry_raw_')
    fd_f, final_path = tempfile.mkstemp(suffix='.wav', prefix='philcry_fin_')
    os.close(fd_r)
    os.close(fd_f)
    try:
        rec_typ = 'raw' if use_raw else 'wav'
        auto_ch = bool(CONFIG.get('audio_arecord_auto_ch_fallback', True))
        auto_fmt = bool(CONFIG.get('audio_arecord_auto_format_fallback', True))
        skip_sox = bool(CONFIG.get('audio_arecord_skip_sox', False))

        dev_chain: list[str] = [device.strip()]
        for dv in _silent_recovery_devices(device):
            s = dv.strip()
            if s and s not in dev_chain:
                dev_chain.append(s)
        dev_chain = _dedupe_ordered_device_chain(dev_chain)

        # Voice HAT: try ``plughw:`` before ``hw:`` (some ALSA setups return all-zero PCM on ``hw`` until plug routes).
        if bool(CONFIG.get('audio_arecord_voicehat_plughw_before_hw', True)) and looks_like_voicehat_device(
            CONFIG
        ):
            plugs: list[str] = []
            hws: list[str] = []
            other: list[str] = []
            for xs in dev_chain:
                xl = xs.lower()
                vb = _voicehat_related_device(xs)
                if vb and xl.startswith('plughw:'):
                    plugs.append(xs.strip())
                elif vb and xl.startswith('hw:'):
                    hws.append(xs.strip())
                else:
                    other.append(xs.strip())
            dev_chain = _dedupe_ordered_device_chain(plugs + hws + other)

        apply_voicehat_capture_mixer_tweaks(CONFIG, verbose=False)

        hp = str(int(CONFIG['mic_sox_highpass_hz']))
        lp = str(int(CONFIG['mic_sox_lowpass_hz']))
        comp = str(CONFIG['mic_sox_compand'])
        xfer = str(CONFIG['mic_sox_compand_transfer'])
        gdb = float(CONFIG['mic_sox_final_gain_db'])
        gain_last = f'{gdb:+.4g}'

        global _logged_silent_recovery
        y_best: np.ndarray | None = None
        r_last: subprocess.CompletedProcess | None = None
        rr_ls = ff_ls = gr_ls = 0.0

        for ti, dev_try in enumerate(dev_chain):
            if ti > 0:
                apply_voicehat_capture_mixer_tweaks(CONFIG, verbose=False)
                if not _logged_silent_recovery:
                    print(
                        f'  Audio capture: capture was near‑silent on {device!r}. Re-applying ALSA capture '
                        f'levels and switching to {dev_try!r} (silent recovery enabled in CONFIG — see MIC_SPEC).'
                    )
                    _logged_silent_recovery = True
                else:
                    print(f'  Audio capture: still near-silent — trying device {dev_try!r}.')

            retries = max(1, int(CONFIG.get('audio_arecord_silent_retries', 4)))
            delay_retry = float(CONFIG.get('audio_arecord_silent_retry_delay_sec', 0.08))
            verbose_retry = bool(CONFIG.get('audio_arecord_verbose_retry_log', False))

            for attempt in range(retries):
                if attempt > 0:
                    if verbose_retry:
                        print(
                            f'  Audio capture: silent / near-silent buffer — retry {attempt + 1}/{retries} '
                            f'({dev_try!r})'
                        )
                    time.sleep(delay_retry)
                    apply_voicehat_capture_mixer_tweaks(CONFIG, verbose=False)

                r_rec, ach_effective, fmt_effective = _arecord_until_ok(
                    raw_path,
                    device=dev_try,
                    rec_typ=rec_typ,
                    dur_sec=dur_sec,
                    rate=rate,
                    ach=ach,
                    fmt=str(fmt),
                    auto_ch=auto_ch,
                    auto_fmt=auto_fmt,
                )
                r_last = r_rec

                if not _logged_arecord:
                    note = ''
                    if ach_effective != ach or fmt_effective != fmt:
                        note = f'  [fallback from CONFIG ch={ach} fmt={fmt!r}]'
                    print(
                        f'  Audio capture: arecord_{rec_typ}_sox  device={dev_try!r}  ch={ach_effective}  '
                        f'{fmt_effective} @ {rate} Hz  → SoX (MIC_SPEC) → {sr_target} Hz float32{note}'
                    )
                    _logged_arecord = True

                raw_sz = os.path.getsize(raw_path)
                bps_b = _arecord_bytes_per_sample(fmt_effective) * ach_effective
                expected_pcm = int(rate * dur_sec * bps_b)
                wav_overhead = 0 if use_raw else 9216
                min_sz = max(4096, int(expected_pcm * 0.92) + wav_overhead)
                if raw_sz < min_sz:
                    raise OSError(
                        f'arecord wrote suspiciously small file ({raw_sz} bytes; expected at least ~{min_sz} for '
                        f'~{expected_pcm} PCM bytes (+ WAV header when ``-t wav``). Check ``arecord_device``, mic, '
                        f'cabling, and ``arecord -l``.'
                    )

                if skip_sox:
                    if use_raw:
                        y = _load_raw_pcm_resampled(raw_path, rate, sr_target, fmt_effective, ach_effective)
                    else:
                        y = _load_wav_mono_resampled(raw_path, sr_target)
                    y = _apply_linear_gain(y)
                    rr, rp = _rms_peak(y)
                    rr_ls = ff_ls = gr_ls = rr
                    y_best = y
                    if rr < 1e-8 and CONFIG.get('audio_log_capture_levels', True):
                        print(
                            f'  Audio capture: skip_sox raw RMS={rr:.6f} peak={rp:.6f} raw_bytes={raw_sz} '
                            f'device={dev_try!r} attempt {attempt + 1}/{retries} (if still silent: hardware / ALSA)'
                        )
                        if use_raw:
                            pr = _raw_probe_pcm_body(raw_path, fmt_effective, ach_effective)
                            if pr is not None:
                                print(
                                    f'  Raw PCM probe: abs_max_per_ch={pr.get("abs_max_per_ch")!r} '
                                    f'rms_per_ch={pr.get("rms_ch")!r}'
                                )
                        else:
                            pb = _wav_probe_pcm_body(raw_path)
                            if pb is not None:
                                print(
                                    f'  WAV PCM probe: abs_max_int={pb.get("abs_max")} '
                                    f'fmt_ch={pb.get("n_ch_fmt")} rms_per_ch={pb.get("rms_ch")!r}'
                                )
                    if rr >= 1e-8:
                        _maybe_print_arecord_silent_hints(rr, rr, rr, r_rec.stderr)
                        return _trim_or_pad_capture(y, n_samples)
                    continue

                enc = _sox_raw_file_type(fmt_effective)
                if use_raw:
                    sox_cmd = [
                        'sox',
                        '-t',
                        enc,
                        '-r',
                        str(rate),
                        '-c',
                        str(ach_effective),
                        raw_path,
                        final_path,
                        'highpass',
                        hp,
                        'lowpass',
                        lp,
                        'compand',
                        comp,
                        xfer,
                        '0',
                        '-90',
                        '0.1',
                        'gain',
                        '-n',
                        'gain',
                        gain_last,
                    ]
                else:
                    sox_cmd = [
                        'sox',
                        raw_path,
                        final_path,
                        'highpass',
                        hp,
                        'lowpass',
                        lp,
                        'compand',
                        comp,
                        xfer,
                        '0',
                        '-90',
                        '0.1',
                        'gain',
                        '-n',
                        'gain',
                        gain_last,
                    ]
                r_sox = subprocess.run(sox_cmd, capture_output=True, text=True, timeout=120.0)
                if r_sox.returncode != 0:
                    err = (r_sox.stderr or r_sox.stdout or '').strip()
                    raise OSError(f'sox failed (exit {r_sox.returncode}): {err}')

                if use_raw:
                    y_raw = _load_raw_pcm_resampled(raw_path, rate, sr_target, fmt_effective, ach_effective)
                else:
                    y_raw = _load_wav_mono_resampled(raw_path, sr_target)
                y_work = _load_wav_mono_resampled(final_path, sr_target)

                rr, rp = _rms_peak(y_raw)
                fr, fp = _rms_peak(y_work)

                if fr < 1e-10 and rr >= 1e-6:
                    y_work = y_raw

                y_work = _apply_linear_gain(y_work)
                gr, gp = _rms_peak(y_work)

                rr_ls, ff_ls, gr_ls = rr, fr, gr
                y_best = np.clip(y_work.astype(np.float32), -1.0, 1.0)

                if CONFIG.get('audio_log_capture_levels', True) and (fr < 1e-8 or rr < 1e-8 or gr < 1e-8):
                    def _fmt(v: float) -> str:
                        return f'{v:.3e}' if abs(v) < 1e-4 and v != 0.0 else f'{v:.6f}'

                    lg = float(CONFIG.get('audio_capture_linear_gain', 1.0))
                    print(
                        f'  Audio capture levels ({dev_try}) attempt {attempt + 1}/{retries}: '
                        f'after_arecord RMS={_fmt(rr)} peak={_fmt(rp)} → '
                        f'after_sox RMS={_fmt(fr)} peak={_fmt(fp)} → after_gain RMS={_fmt(gr)} peak={_fmt(gp)} '
                        f'(raw_wav_bytes={raw_sz}; linear_gain={lg:.3g})'
                    )
                    if rr >= 1e-6 and fr < 1e-8:
                        print(
                            '  Hint: SoX produced silence but arecord had signal — try CONFIG '
                            '`audio_arecord_skip_sox`: True or lower ``mic_sox_final_gain_db`` / simplify SoX chain.'
                        )
                    if not use_raw:
                        pb = _wav_probe_pcm_body(raw_path)
                        if pb is not None:
                            am = int(pb.get('abs_max', -1))
                            rch = pb.get('rms_ch')
                            extra = ''
                            if rch is not None and len(rch) > 0:
                                extra = f' rms_per_ch={rch!r}'
                            print(
                                f'  WAV PCM probe (arecord file): nbytes={pb.get("nbytes")} fmt_ch={pb.get("n_ch_fmt")} '
                                f'abs_max_int={am}{extra}'
                            )
                            if am == 0:
                                print(
                                    '  → Samples in the WAV are all zero — not a decoder bug. Unmute / raise capture in '
                                    '``alsamixer`` (try F6 → Voice HAT card), or try '
                                    '``plughw`` / ``hw`` swap (silent recovery retries automatically).'
                                )

                if gr >= 1e-8:
                    _maybe_print_arecord_silent_hints(rr, fr, gr, r_rec.stderr)
                    return _trim_or_pad_capture(y_best, n_samples)

        if y_best is None or r_last is None:
            raise OSError('arecord finished without producing a buffer (internal error).')

        _maybe_print_arecord_silent_hints(rr_ls, ff_ls, gr_ls, r_last.stderr)
        return _trim_or_pad_capture(y_best, n_samples)
    finally:
        for p in (raw_path, final_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def capture_audio() -> np.ndarray:
    """
    Block for ``clip_duration`` seconds and capture mono audio for ONNX preprocessing.

    Returns:
        (80000,) float32 array in range [-1.0, 1.0] when ``sample_rate`` is 16000 and duration 5 s.

    Backend ``arecord_sox`` follows ``MIC_SPEC.txt``. Backend ``sounddevice`` uses PortAudio only.
    """
    backend = CONFIG.get('audio_capture_backend', 'sounddevice')
    if backend == 'arecord_sox':
        return _capture_arecord_sox()

    n_samples = CONFIG['n_samples']
    sr_target = CONFIG['sample_rate']
    clip_dur = float(CONFIG['clip_duration'])
    dev = CONFIG.get('audio_input_device')
    allow_resample = CONFIG.get('audio_allow_native_sr_resample', True)
    ch = int(CONFIG.get('audio_capture_channels', 1))

    def int16_block_to_float_mono(block: np.ndarray) -> np.ndarray:
        if block.ndim == 2 and block.shape[1] > 1:
            x = np.mean(block.astype(np.float32), axis=1)
        else:
            x = block.reshape(-1).astype(np.float32)
        return np.clip(x / 32768.0, -1.0, 1.0)

    global _logged_input_device
    if not _logged_input_device:
        _logged_input_device = True
        try:
            idx = _input_device_index()
            info = sd.query_devices(idx, 'input')
            print(
                f'  Audio capture: sounddevice [{idx}] {info["name"]}  '
                f'(default_sr={info["default_samplerate"]:.0f} Hz, target {sr_target} Hz)'
            )
        except Exception as ex:
            print(f'  Audio capture: device query failed ({ex}); target {sr_target} Hz')

    if CONFIG.get('audio_stop_between_windows', True):
        try:
            sd.stop()
            sd.wait()
        except Exception:
            pass

    def record_float(samplerate: float, num_frames: int) -> np.ndarray:
        kwargs = dict(samplerate=samplerate, channels=ch, dtype='int16')
        if dev is not None:
            kwargs['device'] = dev
        block = sd.rec(num_frames, **kwargs)
        sd.wait()
        return int16_block_to_float_mono(block)

    def trim_or_pad(y: np.ndarray, length: int) -> np.ndarray:
        if len(y) >= length:
            return y[:length].copy()
        return np.pad(y, (0, length - len(y)), mode='constant')

    try:
        y = record_float(sr_target, n_samples)
        return trim_or_pad(y, n_samples)
    except OSError:
        if not allow_resample:
            raise

    idx = _input_device_index()
    try:
        info = sd.query_devices(idx, 'input')
        sr_native = float(info.get('default_samplerate') or 0.0)
    except Exception:
        sr_native = 0.0
    if sr_native < 8000.0:
        sr_native = 48000.0

    global _logged_resample_fallback
    candidates = [sr_native]
    for hz in (48000, 44100, 32000, 22050, 96000):
        if abs(hz - sr_native) > 1 and hz not in candidates:
            candidates.append(float(hz))

    last_err = None
    for sr_try in candidates:
        n_rec = max(1, int(np.ceil(clip_dur * sr_try)))
        try:
            y = record_float(sr_try, n_rec)
            y_rs = librosa.resample(y, orig_sr=sr_try, target_sr=float(sr_target), res_type='kaiser_fast')
            y_out = trim_or_pad(y_rs.astype(np.float32), n_samples)
            if not _logged_resample_fallback:
                _logged_resample_fallback = True
                print(
                    f'  Audio capture: {sr_target} Hz not accepted — using {sr_try:.0f} Hz → resample → {sr_target} Hz '
                    f'(set audio_input_device in config if this is the wrong mic)'
                )
            return np.clip(y_out, -1.0, 1.0)
        except OSError as e:
            last_err = e
            continue

    raise OSError(
        f'Could not open mic at {sr_target} Hz or resample from {candidates[:4]}… '
        f'Check `python -m sounddevice`, ALSA / I2S, and audio_input_device. Last error: {last_err}'
    ) from last_err


def listen_meter_features(
    waveform: np.ndarray,
    sr: int | None = None,
    *,
    level_ref_rms: float | None = None,
    peak_band_hz: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """
    Map a short mono buffer to (level_0_1, dominant_hz) for the LISTENING LCD meter.

    Level is RMS vs ``lcd_listen_meter_level_ref_rms``; peak is argmax |FFT| inside band.
    """
    sr_i = int(sr if sr is not None else CONFIG['sample_rate'])
    ref = float(
        level_ref_rms
        if level_ref_rms is not None
        else CONFIG.get('lcd_listen_meter_level_ref_rms', 0.1)
    )
    ref = max(ref, 1e-6)
    band = peak_band_hz or CONFIG.get('lcd_listen_meter_peak_band_hz', (120, 4000))
    lo, hi = float(band[0]), float(band[1])

    y = np.asarray(waveform, dtype=np.float64).flatten()
    if y.size < 32:
        return 0.0, 0.0

    rms = float(np.sqrt(np.mean(y * y)))
    level = float(np.clip(rms / ref, 0.0, 1.0))

    w = y * np.hanning(len(y))
    mag = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(y), 1.0 / float(sr_i))
    m = (freqs >= lo) & (freqs <= hi)
    if not np.any(m):
        return level, 0.0
    sub = mag[m]
    sub_f = freqs[m]
    peak_hz = float(sub_f[int(np.argmax(sub))])
    return level, peak_hz


def _capture_peek_sounddevice(duration_sec: float) -> np.ndarray:
    """Short mono peek for LISTENING meter (same device path as ``capture_audio``)."""
    sr_target = int(CONFIG['sample_rate'])
    ch = int(CONFIG.get('audio_capture_channels', 1))
    dev = CONFIG.get('audio_input_device')
    d = max(0.05, min(float(duration_sec), 2.0))
    n_frames = max(1, int(round(d * sr_target)))

    if CONFIG.get('audio_stop_between_windows', True):
        try:
            sd.stop()
            sd.wait()
        except Exception:
            pass

    def int16_block_to_float_mono(block: np.ndarray) -> np.ndarray:
        if block.ndim == 2 and block.shape[1] > 1:
            x = np.mean(block.astype(np.float32), axis=1)
        else:
            x = block.reshape(-1).astype(np.float32)
        return np.clip(x / 32768.0, -1.0, 1.0)

    kwargs = dict(samplerate=float(sr_target), channels=ch, dtype='int16')
    if dev is not None:
        kwargs['device'] = dev
    block = sd.rec(n_frames, **kwargs)
    sd.wait()
    y = int16_block_to_float_mono(block)
    return _apply_linear_gain(y.astype(np.float32))


def _capture_peek_arecord(duration_sec: float) -> np.ndarray:
    """
    Short WAV peek for LISTENING meter (no SoX chain — faster; level is indicative only).
    """
    for exe in ('arecord',):
        if shutil.which(exe) is None:
            raise OSError('arecord not on PATH (alsa-utils)')

    sr_target = int(CONFIG['sample_rate'])
    device = CONFIG.get('arecord_device', 'plughw:CARD=sndrpigooglevoi,DEV=0')
    fmt = CONFIG.get('arecord_format', 'S32_LE')
    rate = int(CONFIG.get('arecord_rate', 48000))
    ach = _effective_arecord_channel_count()
    d = max(0.25, min(float(duration_sec), 2.0))

    fd, raw_path = tempfile.mkstemp(suffix='.wav', prefix='philcry_peek_')
    os.close(fd)
    try:
        r_rec, ach_effective, fmt_effective = _arecord_until_ok(
            raw_path,
            device=device.strip(),
            rec_typ='wav',
            dur_sec=float(d),
            rate=rate,
            ach=ach,
            fmt=str(fmt),
            auto_ch=bool(CONFIG.get('audio_arecord_auto_ch_fallback', True)),
            auto_fmt=bool(CONFIG.get('audio_arecord_auto_format_fallback', True)),
        )
        if r_rec.returncode != 0:
            raise OSError((r_rec.stderr or r_rec.stdout or 'arecord failed').strip())

        y_mono, _sr_file = _wav_read_mono_normalized(raw_path)
        if y_mono is None or _sr_file is None:
            try:
                inf = sf.info(raw_path)
                _sr_file = int(inf.samplerate)
                y_raw = sf.read(raw_path, dtype='float32', always_2d=True)
                if y_raw.ndim == 2 and y_raw.shape[1] > 1:
                    y_mono = _downmix_interleaved_float(np.asarray(y_raw, dtype=np.float64)).astype(np.float32)
                else:
                    y_mono = np.asarray(y_raw, dtype=np.float32).reshape(-1)
            except Exception as e:
                raise OSError(f'peek WAV read failed: {e}') from e

        y_mono = np.asarray(y_mono, dtype=np.float32).flatten()
        if _sr_file != sr_target:
            y_mono = librosa.resample(
                y_mono,
                orig_sr=float(_sr_file),
                target_sr=float(sr_target),
                res_type='kaiser_fast',
            ).astype(np.float32)
        return _apply_linear_gain(np.clip(y_mono, -1.0, 1.0))
    finally:
        try:
            os.unlink(raw_path)
        except OSError:
            pass


def capture_audio_peek(duration_sec: float | None = None) -> np.ndarray:
    """
    Short mono capture at CONFIG ``sample_rate`` for LISTENING-screen metering only.

    Does not replace the main ``clip_duration`` ONNX window.
    """
    d = float(
        duration_sec
        if duration_sec is not None
        else CONFIG.get('lcd_listen_meter_chunk_sec', 0.2)
    )
    backend = CONFIG.get('audio_capture_backend', 'sounddevice')
    if backend == 'arecord_sox':
        return _capture_peek_arecord(max(0.25, d))
    return _capture_peek_sounddevice(d)


if __name__ == '__main__':
    print('Testing audio capture...')
    print(f"  Recording {CONFIG['clip_duration']}s at {CONFIG['sample_rate']} Hz (backend={CONFIG.get('audio_capture_backend')})...")
    try:
        audio = capture_audio()
        print(f'  Shape: {audio.shape}')
        print(f'  Dtype: {audio.dtype}')
        print(f'  Range: [{audio.min():.4f}, {audio.max():.4f}]')
        print('  ✓ Audio capture OK')
    except Exception as e:
        print(f'  ✗ Audio capture failed: {e}')
        print('  (Expected off-device without Voice HAT / arecord / sounddevice)')
