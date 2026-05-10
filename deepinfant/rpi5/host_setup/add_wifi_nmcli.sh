#!/usr/bin/env bash
# Save a WiFi network with NetworkManager (Bookworm). Run ON the Raspberry Pi.
# Usage: ./add_wifi_nmcli.sh 'SSID' 'password'
# Run again for each location (home, school); both auto-connect when in range.
#
# Optional: WIFI_AUTCONNECT_PRIORITY=20 ./add_wifi_nmcli.sh 'HomeSSID' 'pass'
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 'WiFi_SSID' 'password'"
  exit 1
fi

SSID=$1
PASS=$2

if ! command -v nmcli >/dev/null 2>&1; then
  echo "nmcli not found. Install NetworkManager or use raspi-config → WLAN."
  exit 1
fi

WLAN=$(nmcli -t -f DEVICE,TYPE device status | awk -F: '$2 == "wifi" { print $1; exit }')
if [[ -z "${WLAN}" ]]; then
  echo "No WiFi device found. Is WiFi enabled?"
  nmcli device status
  exit 1
fi

echo "Connecting $WLAN to SSID: $SSID"
sudo nmcli device wifi connect "$SSID" password "$PASS" ifname "$WLAN" autoconnect yes

CON=$(nmcli -g GENERAL.CONNECTION device show "$WLAN" 2>/dev/null | head -1 | tr -d ' ')
if [[ -z "${CON}" || "${CON}" == '--' ]]; then
  echo "Connected, but could not read connection profile name; check with: nmcli connection show"
  exit 0
fi

PRI=${WIFI_AUTCONNECT_PRIORITY:-15}
sudo nmcli connection modify "$CON" connection.autoconnect yes
sudo nmcli connection modify "$CON" connection.autoconnect-priority "$PRI"

echo
echo "Profile: $CON (priority $PRI)"
nmcli connection show "$CON" | grep -E 'autoconnect|ssid' || true
echo
echo "OK — this network will connect automatically when in range."
