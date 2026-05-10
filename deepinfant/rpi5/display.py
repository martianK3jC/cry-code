"""
PhilCry — TFT LCD (RPi5): text screens on dark background plus optional LISTENING
level/frequency meter (bar + peak Hz). Portrait compose / transpose unchanged.
"""

import os
import time
import traceback
from PIL import Image, ImageDraw, ImageFont

from config import CONFIG

# luma.lcd serial.bitbang accepts only these bus_speed_hz values (LCD_SPEC.txt).
LUMA_SPI_BUS_SPEED_CHOICES = (
    500_000,
    1_000_000,
    2_000_000,
    4_000_000,
    8_000_000,
    16_000_000,
    20_000_000,
    24_000_000,
    28_000_000,
    32_000_000,
    36_000_000,
    40_000_000,
    44_000_000,
    48_000_000,
    50_000_000,
    52_000_000,
)


def _nearest_spi_hz(hz: int) -> int:
    return min(LUMA_SPI_BUS_SPEED_CHOICES, key=lambda x: abs(x - hz))


def _portrait_transpose_for_config(im: Image.Image) -> Image.Image:
    """
    Map portrait (240×320) → panel (320×240) without resampling.

    ``cw90`` matches former ``rotate(-90, expand=True)`` (clockwise 90° on screen).
    Use ``ccw90`` if the image appears sideways.
    """
    orient = str(CONFIG.get('ili9341_portrait_transpose', 'cw90')).lower().strip()
    if orient in ('ccw90', 'countercw', 'ccw', '-90'):
        return im.transpose(Image.ROTATE_90)
    return im.transpose(Image.ROTATE_270)


# Fallback dimensions when display init fails (headless). Portrait compose uses ili9341_portrait_* from CONFIG.
DISPLAY_FALLBACK_W = 240
DISPLAY_FALLBACK_H = 320


def _sleep_interruptible(seconds: float, chunk: float = 0.25) -> None:
    """Sleep in chunks so Ctrl+C stops promptly."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        remain = deadline - time.monotonic()
        if remain <= 0:
            break
        time.sleep(min(chunk, remain))


def _lcd_display_title(class_name: str) -> str:
    """Human-facing LCD title (deployment colours map to these strings)."""
    if not class_name or class_name == 'uncertain':
        return 'UNCERTAIN'
    return LCD_DISPLAY_TITLE.get(class_name, class_name.replace('_', '').upper())


LCD_DISPLAY_TITLE = {
    'hungry': 'HUNGRY',
    'sleepy': 'TIRED',
    'burping': 'BURPING',
    'discomfort': 'DISCOMFORT',
    'belly_pain': 'BELLYPAIN',
}


# Class colours — label line and confidence line share the same fill (field deployment palette).
CLASS_COLORS = {
    'hungry':     '#E74C3C',   # red
    'sleepy':     '#F1C40F',   # yellow (shown as TIRED)
    'burping':    '#27AE60',   # green
    'discomfort': '#3498DB',   # blue
    'belly_pain': '#8E44AD',   # violet
    'uncertain':  '#95A5A6',   # grey
}

# Background colour (hex + RGB for PIL rotate fill).
BG_COLOR = '#1a1a2e'
BG_RGB = (26, 26, 46)
TEXT_COLOR = '#ffffff'
SPLASH_TITLE_COLOR = '#FFD700'


class _BacklightPassthrough:
    """
    TFT backlight is already ON (wired to 3V3/jumper).
    Avoids touching GPIO_LIGHT — required when GPIO18 belongs to I2S (see audio_capture pins).
    """
    __slots__ = ()

    def __call__(self, enabled):
        pass

    def cleanup(self):
        pass


class DeepInfantDisplay:
    """Controller for the 2.8" ILI9341 TFT SPI display."""

    def __init__(self):
        """
        Initialize the ILI9341 display.

        Typical wiring: MOSI GPIO10, SCLK GPIO11, CE0 GPIO8 (or ``ili9341_gpio_cs``
        for CE on another BCM pin). DC / RST from CONFIG keys ``ili9341_gpio_dc`` /
        ``ili9341_gpio_rst``.

        IMPORTANT: ``luma`` defaults to GPIO18 for backlight. That clashes with PhilCry's
        I2S mic (GPIO18–20 per ``audio_capture``). Default ``ili9341_software_backlight``
        False uses a passive backlight shim (assume backlight is wired or jumpered ON).
        Set True only when BL connects to ``ili9341_gpio_light`` and does not collide with I2S.

        ``ili9341_full_framebuffer True`` redraws the whole TFT each paint (recommended if pixels
        “stick”). ``ili9341_init_visual chroma`` gives a brief white/black/red startup pattern — if
        the panel stays a flat white glare with no flashes, tune ``ili9341_bgr``, ``ili9341_rotate``, and SPI Hz.
        """
        self.device = None
        self._dw, self._dh = DISPLAY_FALLBACK_W, DISPLAY_FALLBACK_H
        self.lcd_ready = False

        if CONFIG.get('ili9341_force_headless', False):
            print(
                "  ILI9341: ili9341_force_headless=True — skipping hardware init (headless / SSH-only)."
            )
            self._load_fonts()
            self._splash_sec = float(CONFIG.get('splash_duration_seconds', 3.0))
            return

        try:
            from luma.core.framebuffer import diff_to_previous, full_frame
            from luma.core.interface.serial import spi, gpio_cs_spi
            from luma.lcd.device import ili9341

            # luma ili9341 only accepts (320,240), (240,240), or (320,180)—not (240,320).
            # Typical 2.8" portrait 240×320 panels use hardware 320×240 + rotate 1 or 3.
            spi_port = int(CONFIG.get('ili9341_spi_port', 0))
            spi_dev = int(CONFIG.get('ili9341_spi_device', 0))
            spidev_path = f"/dev/spidev{spi_port}.{spi_dev}"
            if not os.path.exists(spidev_path):
                listed = sorted(
                    p
                    for p in os.listdir("/dev")
                    if p.startswith("spidev") and not p.endswith("~")
                )
                hint = f"Found on this system: {listed}" if listed else "No /dev/spidev* nodes — SPI may be disabled."
                raise FileNotFoundError(
                    f"{spidev_path} not found. Enable SPI (sudo raspi-config → Interface Options → SPI), "
                    f"reboot, then match ili9341_spi_port / ili9341_spi_device to `ls /dev/spidev*`. {hint}"
                )
            gpio_dc = int(CONFIG.get('ili9341_gpio_dc', 24))
            gpio_rst = int(CONFIG.get('ili9341_gpio_rst', 25))
            hw_w = int(CONFIG.get('ili9341_hw_width', 320))
            hw_h = int(CONFIG.get('ili9341_hw_height', 240))
            rotate = int(CONFIG.get('ili9341_rotate', 0))
            bgr = bool(CONFIG.get('ili9341_bgr', True))
            hz = _nearest_spi_hz(int(CONFIG.get('ili9341_spi_bus_speed_hz', 1_000_000)))
            hold = float(CONFIG.get('ili9341_reset_hold_s', 0.012))
            rel = float(CONFIG.get('ili9341_reset_release_s', 0.12))
            xfr = int(CONFIG.get('ili9341_spi_transfer_size', 256))

            spi_kw = dict(
                port=spi_port,
                device=spi_dev,
                gpio_DC=gpio_dc,
                gpio_RST=gpio_rst,
                bus_speed_hz=hz,
                transfer_size=xfr,
                reset_hold_time=hold,
                reset_release_time=rel,
            )

            spi_mode = CONFIG.get('ili9341_spi_mode', None)
            if spi_mode is not None:
                spi_kw['spi_mode'] = int(spi_mode)

            gpio_cs = CONFIG.get('ili9341_gpio_cs', None)
            if gpio_cs is not None:
                serial = gpio_cs_spi(**spi_kw, gpio_CS=int(gpio_cs))
            else:
                serial = spi(**spi_kw)

            lcd_kw = {}
            hb = CONFIG.get('ili9341_software_backlight', False)
            gpio_bl = int(CONFIG.get('ili9341_gpio_light', 18))
            if hb:
                if gpio_bl in (18, 19, 20):
                    print(
                        f"  ⚠ ili9341_gpio_light=BCM {gpio_bl} overlaps typical I2S mic wiring (BCM 18–20).\n"
                        "    Rewire backlight LED pad to another free GPIO (e.g. BCM 26) and set ili9341_gpio_light, "
                        "or tie BL high on the board/jumper instead of disabling software backlight."
                    )
                lcd_kw['gpio_LIGHT'] = gpio_bl
                lcd_kw['active_low'] = bool(CONFIG.get('ili9341_backlight_active_low', False))
                if CONFIG.get('ili9341_backlight_pwm_frequency'):
                    lcd_kw['pwm_frequency'] = float(CONFIG['ili9341_backlight_pwm_frequency'])
            else:
                lcd_kw['backlight'] = _BacklightPassthrough()

            h_off = int(CONFIG.get('ili9341_h_offset', 0))
            v_off = int(CONFIG.get('ili9341_v_offset', 0))

            # full_frame OR ili9341_diff_to_previous False → full-panel redraw each paint (less strip/jitter than diff).
            use_full_fb = bool(CONFIG.get('ili9341_full_framebuffer', False))
            use_diff_prev = bool(CONFIG.get('ili9341_diff_to_previous', True))
            framebuffer = (
                full_frame()
                if (use_full_fb or not use_diff_prev)
                else diff_to_previous()
            )

            self.device = ili9341(
                serial,
                width=hw_w,
                height=hw_h,
                rotate=rotate,
                bgr=bgr,
                h_offset=h_off,
                v_offset=v_off,
                framebuffer=framebuffer,
                **lcd_kw,
            )
            self._dw = int(self.device.width)
            self._dh = int(self.device.height)
            blk = Image.new('RGB', (self._dw, self._dh), (0, 0, 0))
            self.device.display(blk)
            # diff_to_previous needs a consistent baseline; duplicate clears reduce first-frame garbage.
            seed_n = int(CONFIG.get('ili9341_diff_seed_frames', 2))
            for _ in range(max(0, seed_n - 1)):
                self.device.display(blk)

            fb_mode = (
                'full_frame'
                if (use_full_fb or not use_diff_prev)
                else 'diff_to_previous'
            )
            vis = CONFIG.get('ili9341_init_visual', 'chroma')
            if vis not in ('off', 'white', 'chroma'):
                vis = 'chroma'
            if vis == 'chroma':
                # Lets you separate "pixels update" vs "only backlight": you should see white, then darker, then red.
                ms_w, ms_k, ms_r = (
                    int(x)
                    for x in CONFIG.get('ili9341_init_chroma_ms', (175, 220, 195))
                )
                self.device.display(Image.new('RGB', (self._dw, self._dh), (255, 255, 255)))
                _sleep_interruptible(ms_w / 1000.0)
                self.device.display(blk)
                _sleep_interruptible(ms_k / 1000.0)
                self.device.display(Image.new('RGB', (self._dw, self._dh), (255, 0, 0)))
                _sleep_interruptible(ms_r / 1000.0)
                self.device.display(blk)
                print(
                    f"  ILI9341 startup pattern ({fb_mode}): white {ms_w} ms → black {ms_k} ms → red {ms_r} ms → black"
                )
            elif vis == 'white':
                flash_ms = int(CONFIG.get('ili9341_init_white_flash_ms', 0))
                if flash_ms > 0:
                    wht = Image.new('RGB', (self._dw, self._dh), (255, 255, 255))
                    self.device.display(wht)
                    _sleep_interruptible(flash_ms / 1000.0)
                    self.device.display(blk)
                    print(
                        f"  ILI9341 startup flash ({fb_mode}): white {flash_ms} ms → black"
                    )

            bl_note = (
                f"gpio_BL=BCM{gpio_bl}"
                if hb
                else "gpio_BL passive (assume BL jumper/3V3 — if screen stays dark, enable software backlight on a spare pin)"
            )
            print(
                f"  ILI9341 OK  draw={self._dw}×{self._dh}  "
                f"(chip {hw_w}×{hw_h}, rotate={rotate}, SPI{spi_port}.{spi_dev} @ {hz // 1_000_000}MHz, "
                f"bgr={bgr}, fb={fb_mode}, {bl_note})"
            )
            self.lcd_ready = True
        except Exception as e:
            print(f"  ⚠ Display init failed: {e}")
            traceback.print_exc()
            print("  Running in headless mode — display calls will be no-ops")
            print(
                "  Hints:\n"
                "    • Stays washed-out / pure white: try ili9341_bgr True/False, ili9341_rotate 0–3, "
                "ili9341_spi_bus_speed_hz (snapped to luma list).\n"
                "      For jitter on dupont wiring use ili9341_full_framebuffer False (diff_to_previous), "
                "transfer_size 256, ~1 MHz SPI — see LCD_SPEC.txt.\n"
                "    • LCD strips / ghost text with diff framebuffer: ensure portrait uses transpose not rotate "
                "(defaults fixed in display.py); try ili9341_diff_seed_frames=2–3 or ili9341_portrait_transpose ccw90.\n"
                "    • CS not on CE0 (BCM8): set ili9341_gpio_cs to your CS BCM pin (e.g. 7 for some CE1 breakouts).\n"
                "    • Blank screen but SPI works: backlight is OFF. Tie BL pad to 3.3 V, or:\n"
                "        ili9341_software_backlight True ; ili9341_gpio_light=<spare BCM, not 18–20>\n"
                "    • Default used GPIO18 backlight; mic is I2S on 18–20 — do not drive BL on BCM18 unless you moved I2S.\n"
                "    • Raspberry Pi 5 / Bookworm: list /dev/spidev* ; match ili9341_spi_port and ili9341_spi_device.\n"
                "      If init fails with GPIO/peripheral errors, upgrade luma + lgpio-backed stack for Pi 5.\n"
                "    • Enable SPI: sudo raspi-config → Interface Options → SPI → Yes; reboot.\n"
                "    • sudo usermod -aG spi,gpio $USER → log out and back in.\n"
                "    • Wrong colours: ili9341_bgr=True ; wrong orientation: ili9341_rotate (0–3).\n"
                "    • Run only python main.py (do not keep a second python display.py attached to SPI)."
            )

        self._load_fonts()

        self._splash_sec = float(CONFIG.get('splash_duration_seconds', 3.0))

    def _load_fonts(self):
        """Try DejaVu TTFs; fall back to PIL bitmap default."""
        self.font_large = ImageFont.load_default()
        self.font_medium = ImageFont.load_default()
        self.font_small = ImageFont.load_default()
        try:
            self.font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
            self.font_medium = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
            self.font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except Exception:
            pass  # Use default fonts

    def _canvas_wh(self):
        if CONFIG.get('ili9341_portrait_compose', True):
            return int(CONFIG['ili9341_portrait_w']), int(CONFIG['ili9341_portrait_h'])
        return self._dw, self._dh

    def _finalize_canvas(self, img: Image.Image) -> Image.Image:
        pw = int(CONFIG.get('ili9341_portrait_w', 240))
        ph = int(CONFIG.get('ili9341_portrait_h', 320))
        if not CONFIG.get('ili9341_portrait_compose', True):
            return img
        if img.size != (pw, ph):
            return img
        if self.device is None:
            return img
        panel = _portrait_transpose_for_config(img)
        dw, dh = int(self._dw), int(self._dh)
        if panel.size != (dw, dh):
            canvas = Image.new('RGB', (dw, dh), BG_RGB)
            canvas.paste(panel, ((dw - panel.width) // 2, (dh - panel.height) // 2))
            return canvas
        return panel

    def _pick_multiline_font(self, draw: ImageDraw.ImageDraw, text: str, max_w: int):
        fonts = []
        for sz in (30, 26, 22, 18, 14):
            try:
                fonts.append(
                    ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', sz)
                )
            except Exception:
                pass
        if not fonts:
            fonts = [self.font_medium]
        for fnt in fonts:
            ok = True
            for line in text.split('\n'):
                bbox = draw.textbbox((0, 0), line, font=fnt)
                if bbox[2] - bbox[0] > max_w:
                    ok = False
                    break
            if ok:
                return fnt
        return fonts[-1]

    def _push_image(self, img: Image.Image, *, display_repeat: int = 1) -> None:
        img = self._finalize_canvas(img)
        if self.device is not None:
            dw, dh = int(self._dw), int(self._dh)
            if img.size != (dw, dh):
                canvas = Image.new('RGB', (dw, dh), BG_RGB)
                canvas.paste(img, ((dw - img.width) // 2, (dh - img.height) // 2))
                img = canvas
            n = max(1, int(display_repeat))
            for _ in range(n):
                self.device.display(img)

    def show_splash(self, *args, **kwargs):
        """PhilCry splash with hard clear."""
        cw, ch = self._canvas_wh()

        # splash frame
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)

        draw.rectangle((0, 0, cw, ch), fill=BG_COLOR)

        draw.text(
            (cw // 2, (ch // 2) + 20),
            'PhilCry',
            fill='yellow',
            font=self.font_large,
            anchor='mm'
        )

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)
        _sleep_interruptible(0.7)

        # hard clear frame to prevent lingering pixels
        clear = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(clear)
        _sleep_interruptible(0.1)

    def show_listening(self):
        """LISTENING — one centred line of text."""
        cw, ch = self._canvas_wh()
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)
        text = 'LISTENING'
        draw.text((cw // 2, ch // 2), text, fill=TEXT_COLOR, font=self.font_large, anchor='mm')

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)

    def show_listening_meter_error(self, err_msg: str):
        """LISTENING meter failed — text only (safe on all Pillow versions)."""
        cw, ch = self._canvas_wh()
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)
        body = f'LISTENING\nMETER ERROR\n{(err_msg or "?")[:44]}'
        font = self._pick_multiline_font(draw, body, cw - 12)
        draw.multiline_text(
            (cw // 2, ch // 2),
            body,
            fill='#E74C3C',
            font=font,
            anchor='mm',
            align='center',
            spacing=8,
        )
        rep = int(CONFIG.get('lcd_listen_meter_lcd_display_repeat', 2))
        self._push_image(img, display_repeat=rep)

    def show_listening_live(self, *args, **kwargs):
        """Simple lowered LISTENING screen — text only."""
        cw, ch = self._canvas_wh()
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)

        draw.rectangle((0, 0, cw, ch), fill=BG_COLOR)

        x = cw // 2

        draw.text((x, 110), 'LISTENING', fill=TEXT_COLOR, font=self.font_large, anchor='mm')
        draw.text((x, 165), 'MIC ACTIVE', fill=TEXT_COLOR, font=self.font_small, anchor='mm')
        draw.text((x, 210), 'WAITING FOR CRY...', fill=TEXT_COLOR, font=self.font_small, anchor='mm')

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)

    def show_analyzing(self):
        """ANALYZING — one centred line of text."""
        cw, ch = self._canvas_wh()
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)
        text = 'ANALYZING'
        draw.text((cw // 2, ch // 2), text, fill=TEXT_COLOR, font=self.font_large, anchor='mm')

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)

    def show_gate_rejected(self, cry_likeness: float):
        """Stage 1 rejected — short centred text only (no bar / banner)."""
        cw, ch = self._canvas_wh()
        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)
        pct = cry_likeness * 100.0
        body = f'NO CRY SIGNAL\n{pct:.0f}%\nLISTENING'
        font = self._pick_multiline_font(draw, body, cw - 16)
        draw.multiline_text(
            (cw // 2, ch // 2),
            body,
            fill='#bdc3c7',
            font=font,
            anchor='mm',
            align='center',
            spacing=10,
        )

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)
        _sleep_interruptible(3)

    def show_result(self, label: str, confidence: float):
        """RESULT — class title + confidence % on next line; class colour only. No bar/footer."""
        cw, ch = self._canvas_wh()
        color = CLASS_COLORS.get(label, CLASS_COLORS['uncertain'])
        title = _lcd_display_title(label)
        pct = confidence * 100.0
        body = f'{title}\n{pct:.0f}%'

        img = Image.new('RGB', (cw, ch), BG_COLOR)
        draw = ImageDraw.Draw(img)

        font = self._pick_multiline_font(draw, body, cw - 16)
        draw.multiline_text(
            (cw // 2, ch // 2),
            body,
            fill=color,
            font=font,
            anchor='mm',
            align='center',
            spacing=12,
        )

        black = Image.new('RGB', (cw, ch), BG_COLOR)
        self._push_image(black)
        self._push_image(img)

        _sleep_interruptible(5)


if __name__ == '__main__':
    print("Testing PhilCry display...")
    display = DeepInfantDisplay()

    print("  Showing SPLASH screen...")
    display.show_splash()

    print("  Showing LISTENING LIVE (meter)...")
    display.show_listening_live(0.42, 412.0)
    time.sleep(1.5)

    print("  Showing LISTENING screen...")
    display.show_listening()
    time.sleep(2)

    print("  Showing ANALYZING screen...")
    display.show_analyzing()
    time.sleep(2)

    print("  Showing RESULT screen (hungry, 0.85)...")
    display.show_result('hungry', 0.85)

    print("  Showing UNCERTAIN screen...")
    display.show_result('uncertain', 0.35)

    print("  ✓ Display test complete")
