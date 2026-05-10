#!/usr/bin/env bash
# One-shot Voice HAT capture diagnostics on Raspberry Pi OS / Debian.
# Run ON THE PI:  bash voicehat_diagnose.sh
# We cannot SSH into your Pi from the dev machine — paste this file over scp or nano.

set +e

echo "═══════════════════════════════════════════════════════════════════"
echo " PhilCry / Google Voice HAT — capture diagnostics"
echo "═══════════════════════════════════════════════════════════════════"

CFG=""
for p in /boot/firmware/config.txt /boot/config.txt; do
  if [[ -f "$p" ]]; then CFG="$p"; break; fi
done

if [[ -n "$CFG" ]]; then
  echo ""
  echo "=== Active firmware config: $CFG (uncommented i2s / Voice HAT lines) ==="
  awk '!/^[[:space:]]*#/ && (/dtparam=i2s/ || /googlevoicehat/) { print NR ":" $0 }' "$CFG"
  VC=$(awk '!/^[[:space:]]*#/ && /googlevoicehat-soundcard/' "$CFG" | wc -l | tr -dc '0-9')
  [[ -z "$VC" ]] && VC=0
  if [[ "$VC" -eq 0 ]]; then
    echo "MISSING: add under [all]: dtparam=i2s=on  and  dtoverlay=googlevoicehat-soundcard  then reboot."
  else
    echo "OK: googlevoicehat dtoverlay present (${VC} line(s))."
    if [[ "$VC" -gt 1 ]]; then
      echo "WARN: duplicate dtoverlay=googlevoicehat-soundcard — remove extras; one [all] block is enough."
    fi
  fi
else
  echo "ERROR: neither /boot/firmware/config.txt nor /boot/config.txt found."
fi

echo ""
echo "=== /proc/asound/cards ==="
cat /proc/asound/cards 2>/dev/null || echo "cannot read cards"

CARD=""
while read -r line; do
  if [[ "$line" =~ ^[[:space:]]*([0-9]+)[[:space:]]+\[([^]]+)\] ]]; then
    idx="${BASH_REMATCH[1]}"
    name="${BASH_REMATCH[2]}"
    lname=$(echo "$name" | tr '[:upper:]' '[:lower:]')
    if [[ "$lname" == *google* ]] || [[ "$lname" == *voice* ]] || [[ "$lname" == *sndrpigooglevoi* ]]; then
      CARD="$idx"
    fi
  fi
done < /proc/asound/cards 2>/dev/null

if [[ -z "$CARD" ]]; then
  echo ""
  echo "No Voice HAT card id matched — dtoverlay may be missing or wrong board."
else
  echo ""
  echo "=== amixer -c $CARD scontrols (empty = no software mute — zeros are driver/hardware) ==="
  amixer -c "$CARD" scontrols 2>&1
  echo ""
  echo "=== amixer -c $CARD contents (first 80 lines) ==="
  amixer -c "$CARD" contents 2>&1 | head -80
fi

echo ""
echo "=== dmesg lines (snd / google / voice / i2s / asoc) ==="
dmesg 2>/dev/null | grep -iE 'snd_|google|voicehat|voice hat|i2s|asoc|pcm512|max98357' | tail -40 || true

echo ""
echo "=== kernel ==="
uname -a

echo ""
echo "=== Quick capture stat (3 s stereo S32, needs exclusive device — stop philcry/pipewire first) ==="
if command -v arecord >/dev/null 2>&1; then
  TMP=$(mktemp /tmp/voicehat_XXXXXX.wav)
  if arecord -D plughw:CARD=sndrpigooglevoi,DEV=0 -f S32_LE -r 48000 -c 2 -d 3 -t wav "$TMP" 2>/dev/null; then
    python3 - "$TMP" <<'PY'
import sys, wave, numpy as np
fn = sys.argv[1]
with wave.open(fn, "rb") as w:
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int32)
print("samples:", x.size, "max_abs:", int(np.max(np.abs(x))) if x.size else None,
      "rms:", float(np.sqrt(np.mean(x.astype(np.float64)**2))) if x.size else None)
PY
    rm -f "$TMP"
  else
    echo "arecord failed (busy?). sudo systemctl stop philcry"
    echo "  systemctl --user stop pipewire pipewire-pulse wireplumber"
    rm -f "$TMP"
  fi
else
  echo "arecord not installed (sudo apt install alsa-utils)."
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo " Interpretation"
echo "═══════════════════════════════════════════════════════════════════"
echo " • If Voice HAT card appears in /proc/asound/cards but max_abs == 0 → overlay/driver loaded; ADC still silent."
echo "   Typical causes: HAT seating/wiring, faulty MEMS, Voice HAT revision vs Pi 5, or kernel quirks — use USB mic for demos."
echo " • No Capture/Mic controls on amixer is NORMAL for this driver; amixer cannot fix all‑zero PCM."
echo " • PhilCry fallback: USB microphone — set CONFIG arecord_device to plughw:CARD=...,DEV=0 from arecord -l."
echo "═══════════════════════════════════════════════════════════════════"
