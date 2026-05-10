"""
Google Voice HAT — best-effort ALSA mixer bootstrap before capture.

When ``arecord`` writes a correctly-sized file but every sample is ``0``, the driver is
delivering silence (muted routing, missing overlay, or hardware). This module applies
common ``amixer`` tweaks (optionally more than once via ``apply_voicehat_capture_mixer_tweaks``);
it cannot fix a missing ``dtoverlay``.
"""

from __future__ import annotations

import re
import shutil
import subprocess

_done = False


def voicehat_card_index() -> int | None:
    """Return ALSA card index for sndrpigooglevoi / Voice HAT, or ``None``."""
    try:
        with open('/proc/asound/cards', encoding='utf-8', errors='replace') as f:
            text = f.read()
    except OSError:
        return None
    for line in text.splitlines():
        m = re.match(r'\s*(\d+)\s+\[([^\]]+)\]', line)
        if not m:
            continue
        lid = m.group(2).lower()
        if 'google' in lid or 'voicehat' in lid or 'sndrpigooglevoi' in lid:
            return int(m.group(1))
    return None


def _amixer_run(card: str | int, args: list[str]) -> None:
    try:
        subprocess.run(
            ['amixer', '-q', '-c', str(card), *args],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def looks_like_voicehat_device(cfg: dict) -> bool:
    """True when ``CONFIG`` ``arecord_device`` names the Google Voice HAT card."""
    dev = str(cfg.get('arecord_device', '')).lower()
    return any(x in dev for x in ('google', 'sndrpigooglevoi', 'voicehat'))


def apply_voicehat_capture_mixer_tweaks(cfg: dict, *, verbose: bool = False) -> int:
    """
    Re-apply best-effort ``amixer`` capture boosts — safe to call every capture cycle when
    ``voicehat_amixer_init`` is True and the ALSA route may have muted between windows.
    Returns number of capture-like controls tweaked.
    """
    if not cfg.get('voicehat_amixer_init', False) or not looks_like_voicehat_device(cfg):
        return 0

    if shutil.which('amixer') is None:
        if verbose:
            print('  Voice HAT ALSA: ``amixer`` not found — ``sudo apt install alsa-utils``')
        return 0

    ci = voicehat_card_index()
    if ci is None:
        if verbose:
            print(
                '  Voice HAT ALSA: no Voice HAT card in ``/proc/asound/cards``. '
                'Add ``dtoverlay=googlevoicehat-soundcard`` to ``/boot/firmware/config.txt``, reboot, '
                'and confirm ``arecord -l`` lists ``sndrpigooglevoi``.'
            )
        return 0

    try:
        r = subprocess.run(
            ['amixer', '-c', str(ci), 'scontrols'],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        if verbose:
            print(f'  Voice HAT ALSA: could not read mixer controls on card {ci}')
        return 0

    raw = (r.stdout or '') + (r.stderr or '')
    names = re.findall(r"Simple mixer control '([^']+)'", raw)
    pat = re.compile(r'(capture|mic|adc|input|pga|digital)', re.I)
    tweaked = 0
    for raw_name in names:
        if not pat.search(raw_name):
            continue
        _amixer_run(ci, ['sset', raw_name, '90%'])
        _amixer_run(ci, ['sset', raw_name, '80%'])
        _amixer_run(ci, ['sset', raw_name, 'cap'])
        _amixer_run(ci, ['sset', raw_name, 'on'])
        _amixer_run(ci, ['sset', raw_name, 'unmute'])
        tweaked += 1

    # Literal names sometimes exist on Voice HAT / CS42L42 but omit words matched by ``pat``.
    for nm in (
        'Capture',
        'Capture Volume',
        'Mic',
        'Mic Capture Volume',
        'Mic Capture',
        'Digital Capture Volume',
    ):
        _amixer_run(ci, ['sset', nm, '90%'])
        _amixer_run(ci, ['sset', nm, 'unmute'])
        _amixer_run(ci, ['sset', nm, 'cap'])

    if verbose:
        if tweaked:
            print(f'  Voice HAT ALSA: tuned {tweaked} capture-related control(s) on card {ci}')
        else:
            print(
                f'  Voice HAT ALSA: no regex-matched capture controls on card {ci} '
                '(also tried literal Capture/Mic names). Silence usually means muted routing, overlay, '
                'or wiring — confirm ``dtoverlay=googlevoicehat-soundcard``, I2S enabled, '
                'and ``arecord -l`` / ``amixer -c N scontrols``.'
            )
    return tweaked


def maybe_voicehat_amixer_init(cfg: dict) -> None:
    """If CONFIG requests it and device looks like Voice HAT, run mixer tweaks once with full logs."""
    global _done
    if _done or not cfg.get('voicehat_amixer_init', False):
        return

    if not looks_like_voicehat_device(cfg):
        _done = True
        return

    apply_voicehat_capture_mixer_tweaks(cfg, verbose=True)
    _done = True
