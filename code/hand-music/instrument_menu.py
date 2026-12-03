"""
Instrument-Menü, komplett per Hand bedienbar.
Zeigt die Instrumente der aktuellen Kategorie (Kategorie wechseln: Einstellungen).

    Öffnen:      linke Hand 🤘 (Zeigefinger + kleiner Finger) ca. 1 Sekunde halten
                 (oder Taste M)
    Auswählen:   mit dem rechten Zeigefinger auf ein Instrument zeigen,
                 dann linke Faust schließen
    Schließen:   linke Hand 🤘 erneut 1 Sekunde halten (oder Taste M)
"""

import cv2

import theme as T
import ui

HOLD_TIME = 1.0
COLS, ROWS = 3, 3
TILE_W, TILE_H, GAP = 236, 104, 14   # feste Kachelgröße – das Raster wird zentriert


def grid_origin(w, h):
    gw, gh = COLS * TILE_W + (COLS - 1) * GAP, ROWS * TILE_H + (ROWS - 1) * GAP
    return (w - gw) // 2, max((h - gh) // 2 - 10, 170)


def is_menu_sign(states):
    """🤘: Zeigefinger und kleiner Finger gestreckt, Mittel- und Ringfinger gebeugt (Daumen egal)."""
    return tuple(states[1:]) == (True, False, False, True)


def tile_rect(i, w, h):
    """Kachel i in Pixeln (x0, y0, x1, y1)."""
    gx, gy = grid_origin(w, h)
    c, r = i % COLS, i // COLS
    x0, y0 = gx + c * (TILE_W + GAP), gy + r * (TILE_H + GAP)
    return x0, y0, x0 + TILE_W, y0 + TILE_H


class InstrumentMenu:
    def __init__(self):
        self.is_open = False
        self.hovered = None
        self.pointer = None          # (x, y) normalisiert
        self._hold_start = None
        self._sign_released = True   # 🤘 muss erst gelöst werden, bevor es erneut zählt
        self._prev_fist = False

    def toggle(self):
        self.is_open = not self.is_open
        self._hold_start = None
        self.hovered = None

    def hold_progress(self, now):
        if self._hold_start is None:
            return 0.0
        return min((now - self._hold_start) / HOLD_TIME, 1.0)

    def update(self, now, left_states, left_present, right_hand, left_fist, n_items=9, size=(960, 720)):
        """Gibt den Index des gewählten Instruments zurück (oder None)."""
        sign = left_present and is_menu_sign(left_states)
        if not sign:
            self._sign_released = True
            self._hold_start = None
        elif self._sign_released:
            if self._hold_start is None:
                self._hold_start = now
            elif now - self._hold_start >= HOLD_TIME:
                self.toggle()
                self._sign_released = False

        selected = None
        if self.is_open:
            self.pointer = right_hand.landmarks[8] if right_hand else None   # Zeigefingerspitze
            self.hovered = None
            if self.pointer:
                px, py = self.pointer[0] * size[0], self.pointer[1] * size[1]
                for i in range(n_items):
                    x0, y0, x1, y1 = tile_rect(i, *size)
                    if x0 <= px < x1 and y0 <= py < y1:
                        self.hovered = i
                        break
            if left_fist and not self._prev_fist and self.hovered is not None:
                selected = self.hovered
                self.is_open = False
                self.hovered = None
        self._prev_fist = left_fist
        return selected

    def draw(self, img, glow, category, current_index):
        h, w = img.shape[:2]
        T.rrect_alpha(img, (0, 0), (w - 1, h - 1), 0, (20, 2, 3), 0.6)
        col = category["color"]
        title = category["name"]
        tw, _ = ui.text_size(title, 1.0, 2)
        gy = grid_origin(w, h)[1]
        ui.text(img, title, ((w - tw) // 2, gy - 44), 1.0, col, 2)
        hint = "right index finger = point  |  left fist = select  |  left index + pinky = close"
        tw, _ = ui.text_size(hint, 0.5, 1)
        ui.text(img, hint, ((w - tw) // 2, gy - 16), 0.5, T.TEXT_FAINT, 1)

        for i, (name, _) in enumerate(category["items"]):
            x0, y0, x1, y1 = tile_rect(i, w, h)
            p1, p2 = (x0, y0), (x1, y1)
            hovered, current = i == self.hovered, i == current_index
            if hovered:
                T.rrect(img, p1, p2, 20, T.mix(T.CARD, col, 0.4), -1)
                T.rrect(img, p1, p2, 20, col, 3)
                glow.rrect(p1, p2, 20, col, 14)
            else:
                T.rrect(img, p1, p2, 20, T.mix(T.CARD, col, 0.12 if current else 0.04), -1)
                T.rrect(img, p1, p2, 20, col if current else T.dim(col, 0.45), 2 if current else 1)
            ui.text(img, str(i + 1), (p1[0] + 14, p1[1] + 26), 0.55, T.dim(col, 0.9), 1)
            tw, _ = ui.text_size(name, 0.8, 2)
            ui.text(img, name, (((p1[0] + p2[0]) - tw) // 2, (p1[1] + p2[1]) // 2 + 10), 0.8,
                    T.TEXT if hovered or current else T.TEXT_DIM, 2)

        if self.pointer:
            p = (int(self.pointer[0] * w), int(self.pointer[1] * h))
            cv2.circle(img, p, 14, T.TEXT, 2, cv2.LINE_AA)
            cv2.circle(img, p, 5, T.CYAN, -1, cv2.LINE_AA)
            glow.circle(p, 14, T.CYAN, 8)

    def draw_hold(self, img, glow, left_hand, now):
        """Fortschrittsring an der linken Hand, solange 🤘 gehalten wird."""
        prog = self.hold_progress(now)
        if prog <= 0 or left_hand is None:
            return
        h, w = img.shape[:2]
        x, y = left_hand.landmarks[9]
        c = (int(x * w), int(y * h))
        cv2.circle(img, c, 40, T.dim(T.PINK, 0.3), 5, cv2.LINE_AA)
        cv2.ellipse(img, c, (40, 40), -90, 0, int(360 * prog), T.PINK, 5, cv2.LINE_AA)
        glow.circle(c, 40, T.PINK, 12)
        txt = "Close menu" if self.is_open else "Instruments"
        tw, _ = ui.text_size(txt, 0.6, 1)
        ui.text(img, txt, (c[0] - tw // 2, c[1] + 66), 0.6, T.PINK)
