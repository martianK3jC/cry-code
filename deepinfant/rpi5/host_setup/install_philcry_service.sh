#!/usr/bin/env bash
# Install systemd unit for boot-time PhilCry. Run ON the Raspberry Pi with sudo.
# Does not modify application Python files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPI5_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PHILCRY_USER="${SUDO_USER:-${USER}}"
if [[ -z "${PHILCRY_USER}" || "${PHILCRY_USER}" == root ]]; then
  PHILCRY_USER="$(id -un 1000 2>/dev/null || echo pi)"
fi

PHILCRY_HOME="$(getent passwd "$PHILCRY_USER" | cut -d: -f6)"
if [[ -z "${PHILCRY_HOME}" ]]; then
  echo "Could not resolve home for user $PHILCRY_USER"
  exit 1
fi

VENV_PY="${RPI5_DIR}/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "Missing venv at $VENV_PY — run: cd $RPI5_DIR && bash setup_pi_venv.sh"
  exit 1
fi

UNIT_SRC="${SCRIPT_DIR}/philcry.service"
UNIT_DST="/etc/systemd/system/philcry.service"

tmp="$(mktemp)"
sed -e "s|PHILCRY_USER|${PHILCRY_USER}|g" \
    -e "s|PHILCRY_HOME|${PHILCRY_HOME}|g" \
    -e "s|PHILCRY_RPI5_DIR|${RPI5_DIR}|g" \
    -e "s|PHILCRY_VENV_PYTHON|${VENV_PY}|g" \
    "$UNIT_SRC" >"$tmp"

echo "Installing $UNIT_DST (user=$PHILCRY_USER, dir=$RPI5_DIR)"
sudo install -m 644 "$tmp" "$UNIT_DST"
rm -f "$tmp"

sudo systemctl daemon-reload
sudo systemctl enable philcry.service
sudo systemctl restart philcry.service

echo
echo "PhilCry service installed. Check with:"
echo "  sudo systemctl status philcry"
echo "  journalctl -u philcry -f"
