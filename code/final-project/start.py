"""
Startbildschirm und Anleitung für Hand Music.

Startbildschirm:  Knöpfe mit der Maus (Spielen, Übungsmodus, Anleitung, Einstellungen, Beenden)
                  oder per Hand: linke Faust ca. 1 Sekunde halten = Spielen
Anleitung:        Übersicht aller Gesten und Tasten (Taste H, Klick zum Schließen)
"""

import math

import cv2

import theme as T
import ui
from finger_signs import NOTE_TO_PATTERN
from sound_engine import NOTE_ORDER

HOLD_TIME = 1.0
BTN_W, BTN_H, BTN_GAP = 300, 50, 12

BUTTONS = [
    ("play", "Free Play", T.CYAN),
    ("practice", "Practice Mode", T.AMBER),
    ("guide", "How to Play", T.ROSE),
    ("settings", "Settings", T.BLUE),
    ("quit", "Quit", T.CORAL),
]


def _inside(r, x, y):
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


class StartScreen:
    def __init__(self):
        self._regions = []
        self._hold_start = None
        self._released = False      # Faust muss erst geöffnet werden (z. B. nach Rückkehr aus dem Spiel)

    def reset(self):
        self._hold_start = None
        self._released = False

    def hold_progress(self, now):
        if self._hold_start is None:
            return 0.0
        return min((now - self._hold_start) / HOLD_TIME, 1.0)

    def update(self, now, left_fist):
        """Gibt True zurück, wenn per Hand gestartet wurde (linke Faust gehalten)."""
        if not left_fist:
            self._released = True
            self._hold_start = None
            return False
        if not self._released:
            return False
        if self._hold_start is None:
            self._hold_start = now
        return now - self._hold_start >= HOLD_TIME

    def click(self, x, y):
        for r, action in self._regions:
            if _inside(r, x, y):
                return action
        return None

    def draw(self, img, glow, now, mouse, left_hand):
        h, w = img.shape[:2]
        cx = w // 2
        self._regions = []

        # Titel
        title = "Hand Music"
        ty = int(h * 0.2)
        tw = ui.width_px(title, 76, "serif")
        T.glow_text(glow, title, (cx - tw // 2, ty), 0, T.dim(T.CYAN, 0.7), family="serif", size=76)
        ui.text_mono(img, "A I   ·   M E D I A P I P E   ·   M U S I C", (cx, ty - 70), 12, T.CYAN, 0.1, "center")
        ui.text_px(img, title, (cx, ty), 76, T.TEXT, "serif", "center")
        ui.text_px(img, "Make music with your hands", (cx, ty + 40), 20, T.TEXT_DIM, "sans", "center")

        # Schwebende Handzeichen
        n = len(NOTE_ORDER)
        step = 78
        x0 = cx - (n - 1) * step // 2
        iy = ty + 110
        for i, note in enumerate(NOTE_ORDER):
            col = T.NOTE_COLORS[note]
            bob = int(6 * math.sin(now * 2.2 + i * 0.7))
            ui.draw_sign_icon(img, x0 + i * step, iy + bob, NOTE_TO_PATTERN[note], 1.0, col, T.mix(T.BG_TOP, col, 0.08))
            glow.circle((x0 + i * step, iy + bob + 10), 18, T.dim(col, 0.35), -1)

        # Knöpfe
        by = iy + 80
        for action, label, col in BUTTONS:
            r = (cx - BTN_W // 2, by, cx + BTN_W // 2, by + BTN_H)
            disabled = False
            hov = not disabled and _inside(r, *mouse)
            primary = action == "play"
            if primary or hov:
                T.rrect(img, r[:2], r[2:], BTN_H // 2, T.mix(T.CARD, col, 0.35 if primary else 0.2), -1)
                T.rrect(img, r[:2], r[2:], BTN_H // 2, col, 3 if hov else 2)
                glow.rrect(r[:2], r[2:], BTN_H // 2, T.dim(col, 1.0 if hov else 0.7), 12)
            else:
                T.rrect_alpha(img, r[:2], r[2:], BTN_H // 2, T.CARD, 0.7)
                T.rrect(img, r[:2], r[2:], BTN_H // 2, T.dim(col, 0.6), 1)
            lw, lh = ui.text_size(label, 0.75, 2)
            ui.text(img, label, (cx - lw // 2, by + (BTN_H + lh) // 2), 0.75,
                    T.TEXT_FAINT if disabled else (T.TEXT if primary or hov else T.TEXT_DIM), 2 if not disabled else 1)
            self._regions.append((r, action))
            by += BTN_H + BTN_GAP

        # Hinweis Handstart
        hint = "or hands-free: hold a left fist for 1 second"
        hw, _ = ui.text_size(hint, 0.55, 1)
        ui.text(img, hint, (cx - hw // 2, min(by + 24, h - 20)), 0.55, T.TEXT_FAINT, 1)

        prog = self.hold_progress(now)
        if prog > 0 and left_hand is not None:
            x, y = left_hand.landmarks[9]
            c = (int(x * w), int(y * h))
            cv2.circle(img, c, 42, T.dim(T.CYAN, 0.3), 5, cv2.LINE_AA)
            cv2.ellipse(img, c, (42, 42), -90, 0, int(360 * prog), T.CYAN, 5, cv2.LINE_AA)
            glow.circle(c, 42, T.CYAN, 12)


class GuideOverlay:
    """Anleitung mit allen Gesten und Tasten."""

    BW, BH = 880, 560

    def __init__(self):
        self.is_open = False

    def toggle(self):
        self.is_open = not self.is_open

    def draw(self, canvas, canvas_glow):
        H, W = canvas.shape[:2]
        T.rrect_alpha(canvas, (0, 0), (W - 1, H - 1), 0, (20, 2, 3), 0.6)
        ox, oy = (W - self.BW) // 2, (H - self.BH) // 2
        img = canvas[oy:oy + self.BH + 1, ox:ox + self.BW + 1]
        glow = T.OffsetGlow(canvas_glow, ox, oy)
        T.rrect(img, (0, 0), (self.BW - 1, self.BH - 1), 26, (46, 8, 10), -1)
        T.rrect(img, (0, 0), (self.BW - 1, self.BH - 1), 26, T.dim(T.ROSE, 0.7), 2)
        glow.rrect((0, 0), (self.BW - 1, self.BH - 1), 26, T.dim(T.ROSE, 0.5), 10)
        ui.text(img, "How to Play", (28, 52), 1.0, T.TEXT, 2)

        # Spalte 1: rechte Hand
        ui.text(img, "Right hand  =  note", (28, 100), 0.65, T.CYAN, 1)
        for i, note in enumerate(NOTE_ORDER):
            col = T.NOTE_COLORS[note]
            gx, gy = 28 + (i % 4) * 78, 120 + (i // 4) * 120
            T.rrect(img, (gx, gy), (gx + 68, gy + 106), 14, T.mix(T.CARD, col, 0.08), -1)
            T.rrect(img, (gx, gy), (gx + 68, gy + 106), 14, T.dim(col, 0.6), 1)
            ui.draw_sign_icon(img, gx + 34, gy + 40, NOTE_TO_PATTERN[note], 0.95, col, T.mix(T.CARD, col, 0.08))
            name = T.note_name(note)
            tw, _ = ui.text_size(name, 0.7, 2)
            ui.text(img, name, (gx + 34 - tw // 2, gy + 96), 0.7, col, 2)

        # Spalte 2: linke Hand
        x2 = 360
        ui.text(img, "Left hand  =  trigger", (x2, 100), 0.65, T.PINK, 1)
        rows = [
            ((0, 0, 0, 0, 0), "Make a fist", "plays the note - hold to sustain"),
            ((1, 1, 1, 1, 1), "Open your hand", "stops the note"),
            ((0, 1, 0, 0, 1), "Index + pinky for 1 s", "instrument menu (point with right)"),
        ]
        for k, (pat, a, b) in enumerate(rows):
            y = 128 + k * 86
            T.rrect(img, (x2, y), (x2 + 68, y + 72), 14, T.mix(T.CARD, T.PINK, 0.08), -1)
            T.rrect(img, (x2, y), (x2 + 68, y + 72), 14, T.dim(T.PINK, 0.6), 1)
            ui.draw_sign_icon(img, x2 + 34, y + 34, pat, 0.85, T.PINK, T.mix(T.CARD, T.PINK, 0.08))
            ui.text(img, a, (x2 + 84, y + 30), 0.6, T.TEXT, 1)
            ui.text(img, b, (x2 + 84, y + 54), 0.5, T.TEXT_DIM, 1)

        # Tasten
        y = 400
        ui.text(img, "Keys", (28, y), 0.65, T.BLUE, 1)
        keys = [("1-9", "Instrument"), ("TAB / E", "Settings"), ("M", "Hand menu"),
                ("G", "Backing track on/off"), ("S", "SoundFont"), ("R", "Reverb"), ("B", "Background"),
                ("H", "How to play"), ("F", "Fullscreen"), ("ESC", "Back  |  Q Quit")]
        for k, (key, what) in enumerate(keys):
            kx, ky = 28 + (k % 3) * 280, y + 30 + (k // 3) * 36
            kw = ui.text_size(key, 0.5, 1)[0] + 20
            T.rrect(img, (kx, ky - 18), (kx + kw, ky + 8), 8, T.dim(T.BLUE, 0.7), 1)
            ui.text(img, key, (kx + 10, ky), 0.5, T.TEXT, 1)
            ui.text(img, what, (kx + kw + 12, ky), 0.5, T.TEXT_DIM, 1)

        ui.text(img, "Click or press ESC to close", (self.BW - 300, self.BH - 20), 0.45, T.TEXT_FAINT, 1)
