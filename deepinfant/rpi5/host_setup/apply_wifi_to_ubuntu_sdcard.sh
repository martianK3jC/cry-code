#!/usr/bin/env bash
# Apply WiFi to Ubuntu Raspberry Pi SD card (boot + netplan + NetworkManager).
# Run on your laptop with the SD inserted (needs sudo).
#
#   # Laptop must be on the WiFi you want the Pi to use:
#   sudo bash apply_wifi_to_ubuntu_sdcard.sh
#
#   # Or pass SSID/password explicitly (any network, laptop can be offline):
#   sudo WIFI_SSID='MyNet' WIFI_PSK='secret' bash apply_wifi_to_ubuntu_sdcard.sh
#
set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Run with sudo, e.g.: sudo bash $0"
  exit 1
fi

if [[ ! -b /dev/mmcblk0 ]]; then
  echo "No /dev/mmcblk0 — insert the Raspberry Pi SD card (USB reader) and try again."
  exit 1
fi

BOOT_DEV=/dev/mmcblk0p1
ROOT_DEV=/dev/mmcblk0p2
if [[ ! -b "$BOOT_DEV" ]] || [[ ! -b "$ROOT_DEV" ]]; then
  echo "Expected $BOOT_DEV and $ROOT_DEV — unexpected partition layout."
  exit 1
fi

BOOT_MNT=$(mktemp -d /tmp/pi_boot.XXXXXX)
ROOT_MNT=$(mktemp -d /tmp/pi_root.XXXXXX)
cleanup() {
  umount -l "$BOOT_MNT" 2>/dev/null || true
  umount -l "$ROOT_MNT" 2>/dev/null || true
  rmdir "$BOOT_MNT" 2>/dev/null || true
  rmdir "$ROOT_MNT" 2>/dev/null || true
}
trap cleanup EXIT

mount "$BOOT_DEV" "$BOOT_MNT"
mount "$ROOT_DEV" "$ROOT_MNT"

NC_BOOT="$BOOT_MNT/network-config"
NC_ROOT="$ROOT_MNT/etc/netplan/50-cloud-init.yaml"

export WIFI_SSID WIFI_PSK
python3 - "$NC_BOOT" "$NC_ROOT" "$ROOT_MNT" <<'PY'
import os, re, subprocess, sys, uuid
import yaml

boot_path, root_path, root_mnt = sys.argv[1], sys.argv[2], sys.argv[3]

ssid = os.environ.get("WIFI_SSID", "").strip()
psk = os.environ.get("WIFI_PSK", "").strip()

if not ssid or not psk:
    out = subprocess.check_output(
        ["nmcli", "-t", "-f", "NAME,TYPE", "connection", "show", "--active"],
        text=True,
    )
    con = None
    for line in out.strip().splitlines():
        parts = line.split(":", 1)
        if len(parts) == 2 and parts[1] == "802-11-wireless":
            con = parts[0]
            break
    if not con:
        print("No active Wi-Fi on this laptop and WIFI_SSID/WIFI_PSK not set.")
        print("Connect the laptop to the target WiFi, or run:")
        print("  sudo WIFI_SSID='...' WIFI_PSK='...' bash apply_wifi_to_ubuntu_sdcard.sh")
        sys.exit(1)
    ssid = subprocess.check_output(
        ["nmcli", "-g", "802-11-wireless.ssid", "connection", "show", con],
        text=True,
    ).strip()
    psk = subprocess.check_output(
        ["nmcli", "-s", "-g", "802-11-wireless-security.psk", "connection", "show", con],
        text=True,
    ).strip()

if not ssid or not psk:
    print("Missing SSID or password.")
    sys.exit(1)

# --- cloud-init / netplan (boot + root) ---
data = None
if os.path.isfile(boot_path):
    with open(boot_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
if data is None:
    data = {
        "network": {
            "version": 2,
            "ethernets": {
                "eth0": {"dhcp4": True, "dhcp6": True, "optional": True},
            },
            "wifis": {
                "wlan0": {
                    "dhcp4": True,
                    "regulatory-domain": "PH",
                    "access-points": {},
                    "optional": True,
                }
            },
        }
    }

net = data.setdefault("network", {})
w = net.setdefault("wifis", {}).setdefault(
    "wlan0",
    {"dhcp4": True, "regulatory-domain": "PH", "access-points": {}, "optional": True},
)
w.setdefault("dhcp4", True)
w.setdefault("regulatory-domain", "PH")
w.setdefault("optional", True)
w.setdefault("access-points", {})[ssid] = {"password": psk}

for path in (boot_path, root_path):
    if path == root_path and not os.path.isdir(os.path.dirname(root_path)):
        os.makedirs(os.path.dirname(root_path), exist_ok=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    os.chmod(path, 0o644 if path == boot_path else 0o600)
    print("Wrote", path)

# --- NetworkManager keyfile on rootfs (main fix after first boot) ---
nm_dir = os.path.join(root_mnt, "etc/NetworkManager", "system-connections")
os.makedirs(nm_dir, mode=0o755, exist_ok=True)
safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", ssid)[:80] or "wifi"
nm_path = os.path.join(nm_dir, f"philcry-{safe}.nmconnection")
uid = str(uuid.uuid4())
# NM .nmconnection format; ssid/psk must not break ini parsing (rare chars in psk usually ok)
text = f"""[connection]
id=philcry-{safe}
uuid={uid}
type=wifi
autoconnect=true
autoconnect-priority=100

[wifi]
mode=infrastructure
ssid={ssid}

[wifi-security]
key-mgmt=wpa-psk
psk={psk}

[ipv4]
method=auto

[ipv6]
method=auto
"""
with open(nm_path, "w", encoding="utf-8") as f:
    f.write(text)
os.chmod(nm_path, 0o600)
print("Wrote NM profile:", nm_path)
print("WiFi configured for SSID:", repr(ssid))
PY

sync
sync
echo
echo "Done. Eject SD → boot Pi on that WiFi → find IP on router → ssh rpi5@IP"
trap - EXIT
cleanup
