"""
Design-Grundlagen für Hand Music: "Neon-Konturen auf Nachtblau".

  * Farbpalette (BGR)
  * Hintergrund mit sanftem Verlauf
  * abgerundete Rechtecke / Kapseln als Konturen
  * Glow-Ebene: weiches Leuchten, in 1/4-Auflösung berechnet (schnell)
"""

import cv2
import numpy as np

# ------------------------------------------------------------------ Farben (BGR)
BG_TOP = (52, 6, 8)         # Nachtblau
BG_BOTTOM = (34, 3, 4)
CARD = (70, 16, 20)         # Füllung von Karten
CARD_LINE = (120, 60, 70)
TEXT = (250, 245, 245)
TEXT_DIM = (175, 140, 145)
TEXT_FAINT = (120, 85, 90)

BLUE = (255, 135, 20)
CYAN = (255, 205, 30)
GREEN = (100, 240, 90)
PINK = (215, 60, 235)
ROSE = (240, 160, 245)
CORAL = (130, 150, 255)
RED = (60, 70, 255)
AMBER = (90, 200, 255)

NOTE_COLORS = {
    "C": RED,
    "D": CORAL,
    "E": AMBER,
    "F": GREEN,
    "G": CYAN,
    "A": BLUE,
    "H": PINK,
    "C'": ROSE,
}
RIGHT_HAND = CYAN    # rechte Hand (Note), solange keine Note gewählt ist

# Anzeigenamen der Handzeichen in englischer Notation (intern heißt die 7. Stufe "H")
NOTE_NAMES = {"C": "C", "D": "D", "E": "E", "F": "F", "G": "G", "A": "A", "H": "B", "C'": "C'"}


def note_name(note):
    return NOTE_NAMES.get(note, note) if note else note
LEFT_HAND = PINK     # linke Hand (Auslöser)


def dim(color, f):
    return tuple(int(min(255, c * f)) for c in color)


def mix(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


# ------------------------------------------------------------------ Hintergrund
_bg_cache = {}


def background(w, h):
    """Hintergrund: tiefes Nachtblau, blauer Lichtkegel von oben, Cyan-Schimmer links,
    Violett unten rechts, dunkle Ränder. Wird einmal pro Größe berechnet."""
    key = (w, h)
    if key not in _bg_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = xx / w, yy / h
        # Grundton: oben etwas heller als unten
        top, bot = np.array((30, 7, 5), np.float32), np.array((20, 4, 4), np.float32)
        img = top * (1 - v[..., None]) + bot * v[..., None]

        def glow(cx, cy, rx, ry, col, strength):
            d = ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2
            return np.exp(-d)[..., None] * strength * np.array(col, np.float32)

        img += glow(0.50, -0.08, 0.30, 0.70, (175, 70, 12), 0.40)    # blauer Lichtkegel von oben
        img += glow(0.50, 0.25, 0.14, 0.45, (200, 110, 25), 0.08)    # heller Kern in der Mitte
        img += glow(0.10, 0.55, 0.18, 0.30, (150, 120, 20), 0.12)    # Cyan links
        img += glow(0.97, 0.97, 0.30, 0.35, (130, 30, 100), 0.30)    # Violett unten rechts
        img += glow(0.03, 1.00, 0.25, 0.22, (110, 30, 60), 0.12)     # Violett unten links (schwach)
        # Vignette: Ränder abdunkeln
        d = ((u - 0.5) * 1.25) ** 2 + ((v - 0.45) * 1.1) ** 2
        img *= np.clip(1.05 - 0.85 * d, 0.30, 1.0)[..., None]
        _bg_cache[key] = np.clip(img, 0, 255).astype(np.uint8)
    return _bg_cache[key].copy()


# ------------------------------------------------------------------ Formen
def rrect(img, p1, p2, r, color, thickness=2):
    """Abgerundetes Rechteck. thickness < 0 = gefüllt."""
    x1, y1 = p1
    x2, y2 = p2
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    t = thickness
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)


def rrect_alpha(img, p1, p2, r, color, alpha):
    """Halbtransparent gefülltes abgerundetes Rechteck."""
    h, w = img.shape[:2]
    x1, y1 = max(p1[0], 0), max(p1[1], 0)
    x2, y2 = min(p2[0], w - 1), min(p2[1], h - 1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2 + 1, x1:x2 + 1]
    over = roi.copy()
    rrect(over, (p1[0] - x1, p1[1] - y1), (p2[0] - x1, p2[1] - y1), r, color, -1)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)


def card(img, p1, p2, color, r=16, fill=0.18, line=2, glow=None, glow_w=6):
    """Karte im Icon-Stil: getönte Füllung + farbige Kontur (+ optional Glow)."""
    rrect_alpha(img, p1, p2, r, mix(CARD, color, 0.35), fill + 0.55)
    rrect(img, p1, p2, r, color, line)
    if glow is not None:
        glow.rrect(p1, p2, r, color, glow_w)


def capsule(img, p1, p2, width, color, stroke=2, fill=None):
    """Kapsel (Linie mit runden Enden) als Kontur – für Finger in den Icons."""
    cv2.line(img, p1, p2, color, width, cv2.LINE_AA)
    if width - 2 * stroke > 0:
        cv2.line(img, p1, p2, fill if fill is not None else CARD, width - 2 * stroke, cv2.LINE_AA)
    for p in (p1, p2):
        cv2.circle(img, p, width // 2, color, -1, cv2.LINE_AA)
        if width // 2 - stroke > 0:
            cv2.circle(img, p, width // 2 - stroke, fill if fill is not None else CARD, -1, cv2.LINE_AA)


# ------------------------------------------------------------------ Glow
class Glow:
    """Leuchtebene: Formen werden in kleiner Auflösung gezeichnet, weichgezeichnet
    und dann aufaddiert. Kostet ~3 ms bei 960x720."""

    def __init__(self, w, h, scale=4, sigma=3.0):
        self.w, self.h, self.s, self.sigma = w, h, scale, sigma
        self.layer = np.zeros((h // scale, w // scale, 3), np.uint8)
        self.used = False

    def _p(self, p):
        return (int(p[0] / self.s), int(p[1] / self.s))

    def line(self, p1, p2, color, width=6):
        self.used = True
        cv2.line(self.layer, self._p(p1), self._p(p2), color, max(int(width / self.s), 1), cv2.LINE_AA)

    def circle(self, c, r, color, width=6):
        self.used = True
        t = -1 if width < 0 else max(int(width / self.s), 1)
        cv2.circle(self.layer, self._p(c), max(int(r / self.s), 1), color, t, cv2.LINE_AA)

    def rrect(self, p1, p2, r, color, width=6):
        self.used = True
        t = -1 if width < 0 else max(int(width / self.s), 1)
        rrect(self.layer, self._p(p1), self._p(p2), int(r / self.s), color, t)

    def poly(self, pts, color):
        self.used = True
        cv2.fillConvexPoly(self.layer, np.array([self._p(p) for p in pts], np.int32), color, cv2.LINE_AA)

    def apply(self, img, strength=1.0):
        if not self.used:
            return img
        g = cv2.GaussianBlur(self.layer, (0, 0), self.sigma)
        g = cv2.resize(g, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if strength != 1.0:
            g = cv2.convertScaleAbs(g, alpha=strength)
        cv2.add(img, g, dst=img)
        self.layer[:] = 0
        self.used = False
        return img


# ------------------------------------------------------------------ Responsive Layout
MIN_CANVAS = (1280, 720)      # kleinste Arbeitsfläche (alles passt hinein)
MAX_CANVAS_AREA = 1600 * 900  # größer wird nicht gerechnet (langsamer Prozessor);
                              # das Bild wird danach weich auf Fenstergröße skaliert


def canvas_size(win_w, win_h):
    """Arbeitsfläche passend zum Fenster: gleiches Seitenverhältnis wie das Fenster
    (nichts wird verzerrt), aber nicht kleiner als MIN_CANVAS und nicht größer als
    MAX_CANVAS_AREA Pixel. Das Fenster skaliert die Fläche dann gleichmäßig."""
    if win_w <= 0 or win_h <= 0:
        return MIN_CANVAS[0], 720
    w, h = float(win_w), float(win_h)
    if w * h > MAX_CANVAS_AREA:
        f = (MAX_CANVAS_AREA / (w * h)) ** 0.5
        w, h = w * f, h * f
    s = max(MIN_CANVAS[0] / w, MIN_CANVAS[1] / h, 1.0)
    return int(w * s) // 2 * 2, int(h * s) // 2 * 2


def viewport(cw, ch, aspect=4 / 3):
    """Bereich, in dem das Kamerabild (4:3) unverzerrt und zentriert liegt."""
    if cw / ch > aspect:
        vh = ch
        vw = int(ch * aspect)
    else:
        vw = cw
        vh = int(cw / aspect)
    return (cw - vw) // 2, (ch - vh) // 2, vw, vh


def remap_hand(hand, vp, cw, ch):
    """Hand-Koordinaten vom Kamerabild auf die Arbeitsfläche umrechnen (normalisiert 0..1)."""
    import copy
    vx, vy, vw, vh = vp
    h2 = copy.copy(hand)
    h2.landmarks = [((vx + x * vw) / cw, (vy + y * vh) / ch) for x, y in hand.landmarks]
    return h2


class OffsetGlow:
    """Glow-Ebene mit Verschiebung – zum Zeichnen in einem Teilbereich."""

    def __init__(self, glow, ox, oy):
        self.g, self.ox, self.oy = glow, ox, oy

    def _p(self, p):
        return (p[0] + self.ox, p[1] + self.oy)

    def line(self, p1, p2, color, width=6):
        self.g.line(self._p(p1), self._p(p2), color, width)

    def circle(self, c, r, color, width=6):
        self.g.circle(self._p(c), r, color, width)

    def rrect(self, p1, p2, r, color, width=6):
        self.g.rrect(self._p(p1), self._p(p2), r, color, width)

    def poly(self, pts, color):
        self.g.poly([self._p(p) for p in pts], color)


def glow_text(glow, s, org, scale, color, thickness=2, family=None, size=None):
    """Text auf die Glow-Ebene schreiben (für leuchtende Überschriften).
    Entweder scale (alte Größe) oder size (Pixel) + family angeben."""
    import ui
    glow.used = True
    px = size if size else scale * ui.PX_PER_SCALE
    f = ui.face(family or ("sans_bold" if thickness >= 2 else "sans"))
    o = (int(org[0] / glow.s), int(org[1] / glow.s))
    if f is None:
        cv2.putText(glow.layer, s, o, cv2.FONT_HERSHEY_DUPLEX, px / ui.PX_PER_SCALE / glow.s, color,
                    max(int(thickness * 2 / glow.s), 1), cv2.LINE_AA)
    else:
        cv2.putText(glow.layer, s, o, color, f, max(int(px / glow.s), 4))
