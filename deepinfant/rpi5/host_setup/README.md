# Raspberry Pi host setup (WiFi, autostart, power button)

This folder is **only** for Pi OS configuration. It does **not** change PhilCry training or inference code (`main.py`, `config.py`, ONNX, etc.).

---

## 1. Find the Pi on the network

After the Pi joins WiFi, reach it by **hostname** (if your router supports mDNS):

- `ping rpi5.local` or `ssh rpi5@rpi5.local`

If `.local` fails:

- Check the router’s DHCP client list for a device named `raspberrypi` / `rpi5`.
- Or connect a monitor once and run: `hostname -I`

Set a fixed memorable hostname (optional):

```bash
sudo raspi-config nonint do_hostname philcry-pi
# reboot
```

---

## 2. Ubuntu SD card only (no USB keyboard, no Ethernet)

If your Pi uses **Ubuntu + cloud-init**, WiFi is in **`network-config`** on the boot partition *and* (after first boot) **`/etc/netplan/50-cloud-init.yaml`** on the root partition. Editing only one may not be enough.

**On your laptop** (SD inserted, WiFi connected to the network the Pi should use):

```bash
sudo bash ~/deepinfant/rpi5/host_setup/apply_wifi_to_ubuntu_sdcard.sh
```

It reads your **current laptop Wi-Fi SSID/password**, merges them into both places on the SD, syncs, unmounts. Then boot the Pi.

Uses **PyYAML** (`python3 -c "import yaml"` must work; `pip install pyyaml` if needed).

After first boot, Ubuntu often **ignores** `network-config` but still reads **NetworkManager** files — this script now writes **`/etc/NetworkManager/system-connections/philcry-*.nmconnection`** on the SD card root as well.

Explicit SSID/password (laptop can be on a different network):

```bash
sudo WIFI_SSID='R@y2.4G' WIFI_PSK='yourpassword' bash apply_wifi_to_ubuntu_sdcard.sh
```

---

## 2b. Save WiFi so it connects automatically (home + school)

**Raspberry Pi OS Bookworm** normally uses **NetworkManager**. Add each network once; the Pi will auto-connect when that SSID is in range (no need to pick manually when you travel).

### Easiest: use the helper script (on the Pi)

```bash
cd ~/deepinfant/rpi5/host_setup
chmod +x add_wifi_nmcli.sh
./add_wifi_nmcli.sh 'YourSSID' 'YourWiFiPassword'
```

Run it again for a **second** SSID (e.g. home). Both stay saved with **autoconnect** enabled.

### Manual `nmcli` (same effect)

```bash
nmcli dev wifi list
sudo nmcli dev wifi connect 'YourSSID' password 'YourWiFiPassword' autoconnect yes
sudo nmcli connection modify 'YourSSID' connection.autoconnect-priority 10
```

Give the network you use most often a **higher** `autoconnect-priority` (e.g. home `20`, school `10`).

### If `nmcli` is missing (older image)

Use **raspi-config → Network Options → WLAN**, or edit `wpa_supplicant` per Raspberry Pi docs.

---

## 3. Boot → start PhilCry automatically (systemd)

**Goal:** every time the Pi gets power, it runs **listen → capture → predict** in a loop with **no laptop**.

**One-time on the Pi** (after `setup_pi_venv.sh`, ONNX + `main.py` work when run by hand):

```bash
cd ~/deepinfant/rpi5/host_setup
chmod +x install_philcry_service.sh
sudo ./install_philcry_service.sh
```

(`sudo` is required so the unit is written under `/etc/systemd/system/`.)

This **enables** the service at boot (`systemctl enable`) and **starts it now**. On crash or error it **restarts** after 5 seconds (`Restart=always`).

**Check that it is really on for next reboot:**

```bash
sudo systemctl is-enabled philcry
```

Should print `enabled`. Live logs:

```bash
journalctl -u philcry -f
```

**Important:** Do **not** also run `python main.py` in another terminal — you would have **two** copies fighting for the mic. If you tested manually before, stop that session, then rely on the service only.

**Unplug test:** `sudo reboot`, wait ~1 minute, then `journalctl -u philcry --no-pager -n 40` — you should see the LISTENING / capture loop.

Stop / disable:

```bash
sudo systemctl stop philcry
sudo systemctl disable philcry
```

Edit the service if your user or path is not `~/deepinfant/rpi5`:

```bash
sudo nano /etc/systemd/system/philcry.service
sudo systemctl daemon-reload
sudo systemctl restart philcry
```

---

## 4. Power button → clean shutdown

Two common setups:

### A) GPIO shutdown (momentary button to GND)

Many tutorials use the **`gpio-shutdown`** overlay: briefly pulling **GPIO3** (physical pin **5**) to **GND** (e.g. pin 6) tells the kernel to power off safely.

1. `sudo nano /boot/firmware/config.txt`
2. Add a new line at the end:

   ```text
   dtoverlay=gpio-shutdown
   ```

3. Reboot, then test the button (use a proper debounced switch; avoid shorts).

If your HAT uses GPIO3 for something else, see overlay options (`gpiopin=`, `active_low=`) in the Raspberry Pi firmware docs.

### B) Keyboard / ACPI “power” event

If your USB keyboard or HAT sends a standard power-key event, ensure poweroff is allowed:

```bash
grep -E '^HandlePowerKey|^#HandlePowerKey' /etc/systemd/logind.conf
```

Uncomment/set `HandlePowerKey=poweroff`, then:

```bash
sudo systemctl restart systemd-logind
```

**PhilCry uses I2S on GPIO 18–20 and TFT on other pins** — default **gpio-shutdown on GPIO3** does not use those pins; still double-check your wiring.

---

## Voice HAT: zeros capture / “Device busy”

**Cursor/advisors cannot SSH into your Pi** — there is no remote control from this repo; only scripts you copy and run yourself.

1. **Busy device:** `sudo systemctl stop philcry` and `systemctl --user stop pipewire pipewire-pulse wireplumber` before `arecord` tests.
2. **All samples zero + no `amixer` Capture controls:** normal for this driver; fixing requires **`dtoverlay=googlevoicehat-soundcard`** + **`dtparam=i2s=on`** in `/boot/firmware/config.txt`, reboot, then see **`MIC_SPEC.txt`** section 0. If still zero after that, treat as **hardware / OS–driver mismatch** (consider a **USB mic** and point CONFIG `arecord_device` at it).

One-shot on the Pi:

```bash
chmod +x voicehat_diagnose.sh
bash voicehat_diagnose.sh
```

Copy `deepinfant/rpi5/host_setup/voicehat_diagnose.sh` from the repo onto the Pi (any folder), then run the two lines above there.

---

## 5. Sync this folder to the Pi

From your laptop (adjust user/host):

```bash
rsync -avz "/path/to/deepinfant/rpi5/host_setup/" rpi5@rpi5.local:~/deepinfant/rpi5/host_setup/
```

---

## Quick checklist before you leave

- [ ] `./add_wifi_nmcli.sh` run for **new** WiFi + once for **home** WiFi (or manual `nmcli`).
- [ ] `nmcli connection show` lists both; autoconnect yes.
- [ ] `./install_philcry_service.sh` run; `systemctl is-enabled philcry` → `enabled`.
- [ ] Power-button overlay or `logind` tested once.
- [ ] You know how to SSH: `ssh rpi5@<ip-or-hostname>.local`
