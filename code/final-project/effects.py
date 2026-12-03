"""
Bühne und Effekte für Hand Music im Stil "Neon-Konturen auf Nachtblau".

  * Stage:          Hintergrund (Nur Linien / Hände im Spotlight / Gedimmt / Kamera)
  * draw_hand:      Hand als leuchtende Kontur mit getönter Handfläche
  * Particles / Ripples: Effekte beim Anschlagen einer Note
  * NoteTrail:      Lauf-Band der gespielten Noten (Grundlage für den Übungsmodus)

Leuchten wird über eine gemeinsame Glow-Ebene (theme.Glow) erzeugt.
"""

import math
import random

import cv2
import numpy as np

import theme as T
from sound_engine import NOTE_ORDER

NOTE_COLORS = T.NOTE_COLORS
NEON_RIGHT = T.RIGHT_HAND
NEON_LEFT = T.LEFT_HAND
dim = T.dim

STAGE_MODES = ["linien", "buehne", "gedimmt", "kamera"]
STAGE_LABELS = {"linien": "Lines only", "buehne": "Hands", "gedimmt": "Dimmed", "kamera": "Camera"}


def note_color(note, default=NEON_RIGHT):
    return NOTE_COLORS.get(note, default)


HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
FINGER_OF_BONE = {}
for _f, _bones in {0: [(1, 2), (2, 3), (3, 4)], 1: [(5, 6), (6, 7), (7, 8)], 2: [(9, 10), (10, 11), (11, 12)],
                   3: [(13, 14), (14, 15), (15, 16)], 4: [(17, 18), (18, 19), (19, 20)]}.items():
    for _b in _bones:
        FINGER_OF_BONE[_b] = _f
TIPS = (4, 8, 12, 16, 20)
PALM = (0, 1, 5, 9, 13, 17)


def hand_points(hand, w, h):
    return [(int(x * w), int(y * h)) for x, y in hand.landmarks]


def hand_center(hand, w, h):
    x, y = hand.landmarks[9]
    return int(x * w), int(y * h)


# ------------------------------------------------------------------ Hand
def draw_hand(img, glow, hand, color, states=None, pulse=0.0, width=3):
    """Hand als Neon-Kontur: getönte Handfläche, leuchtende Finger, Ringe an den Spitzen.
    Gebeugte Finger (states) werden nur schwach angedeutet."""
    h, w = img.shape[:2]
    pts = hand_points(hand, w, h)

    # Handfläche leicht getönt
    hull = cv2.convexHull(np.array([pts[i] for i in PALM], np.int32)).reshape(-1, 2)
    x, y, bw, bh = cv2.boundingRect(hull)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + bw, w), min(y + bh, h)
    if x1 - x0 > 2 and y1 - y0 > 2:
        roi = img[y0:y1, x0:x1]
        over = roi.copy()
        cv2.fillConvexPoly(over, hull - (x0, y0), color, cv2.LINE_AA)
        cv2.addWeighted(over, 0.16, roi, 0.84, 0, roi)
    if glow is not None:
        glow.poly([tuple(p) for p in hull], dim(color, 0.18))

    for a, b in HAND_BONES:
        f = FINGER_OF_BONE.get((a, b))
        on = states is None or f is None or states[f]
        if on:
            cv2.line(img, pts[a], pts[b], color, width, cv2.LINE_AA)
            if glow is not None:
                glow.line(pts[a], pts[b], dim(color, 0.6), width * 4)
        else:
            cv2.line(img, pts[a], pts[b], dim(color, 0.35), 2, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if i in TIPS:
            f = TIPS.index(i)
            if states is None or states[f]:
                r = int(7 + 5 * pulse)
                cv2.circle(img, p, r, T.mix(T.CARD, color, 0.4), -1, cv2.LINE_AA)
                cv2.circle(img, p, r, color, 2, cv2.LINE_AA)
                if glow is not None:
                    glow.circle(p, r + 2, dim(color, 0.6), 8)
            else:
                cv2.circle(img, p, 3, dim(color, 0.4), -1, cv2.LINE_AA)
        elif i not in (2, 3, 6, 7, 10, 11, 14, 15, 18, 19):
            cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)


# Rückwärtskompatibel (finger_test u. a.)
def draw_neon_hand(img, hand, color, states=None, pulse=0.0, width=3):
    draw_hand(img, None, hand, color, states, pulse, width)


# ------------------------------------------------------------------ Bühne
class Stage:
    """Erzeugt das Hintergrundbild in Anzeigegröße."""

    MASK_SCALE = 4

    def __init__(self, mode="linien"):
        self.mode = mode

    def next_mode(self):
        self.mode = STAGE_MODES[(STAGE_MODES.index(self.mode) + 1) % len(STAGE_MODES)]

    def _mask(self, hands, w, h):
        s = self.MASK_SCALE
        mw, mh = w // s, h // s
        m = np.zeros((mh, mw), np.uint8)
        for hand in hands:
            pts = np.array([(int(x * mw), int(y * mh)) for x, y in hand.landmarks], np.int32)
            size = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 4)
            cv2.fillConvexPoly(m, cv2.convexHull(pts), 255, cv2.LINE_AA)
            thick = max(int(size * 0.16), 3)
            for a, b in HAND_BONES:
                cv2.line(m, tuple(pts[a]), tuple(pts[b]), 255, thick, cv2.LINE_AA)
            for i in TIPS:
                cv2.circle(m, tuple(pts[i]), thick // 2 + 1, 255, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 2.0)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None, None
        x0, x1 = max(xs.min() - 1, 0) * s, min(xs.max() + 2, mw) * s
        y0, y1 = max(ys.min() - 1, 0) * s, min(ys.max() + 2, mh) * s
        roi = cv2.resize(m[y0 // s:y1 // s, x0 // s:x1 // s], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        return (x0, y0, x1, y1), roi.astype(np.float32) * (1.0 / 255.0)

    def compose(self, frame, hands, size, vp=None):
        """frame: Kamerabild (gespiegelt), hands: Hände in Arbeitsflächen-Koordinaten,
        size: (w, h) der Arbeitsfläche, vp: Bereich (x, y, w, h) für das Kamerabild."""
        w, h = size
        bg = T.background(w, h)
        if self.mode == "linien":
            return bg
        vx, vy, vw, vh = vp if vp else (0, 0, w, h)
        cam = cv2.resize(frame, (vw, vh))
        if self.mode == "kamera":
            bg[vy:vy + vh, vx:vx + vw] = cam
            return bg
        if self.mode == "gedimmt":
            roi = bg[vy:vy + vh, vx:vx + vw]
            bg[vy:vy + vh, vx:vx + vw] = cv2.addWeighted(cam, 0.35, roi, 0.75, 0)
            return bg
        box, wts = self._mask(hands, w, h)
        if box is None:
            return bg
        x0, y0, x1, y1 = box
        # Spotlight nur innerhalb des Kamerabereichs
        x0, y0 = max(x0, vx), max(y0, vy)
        x1, y1 = min(x1, vx + vw), min(y1, vy + vh)
        if x1 <= x0 or y1 <= y0:
            return bg
        bx0, by0 = box[0], box[1]
        wts = wts[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
        src = cam[y0 - vy:y1 - vy, x0 - vx:x1 - vx]
        bg[y0:y1, x0:x1] = cv2.blendLinear(src, bg[y0:y1, x0:x1], wts, 1.0 - wts)
        return bg


# ------------------------------------------------------------------ Effekte
class Particles:
    def __init__(self):
        self.items = []   # [x, y, vx, vy, life, max_life, color, size]

    def burst(self, pos, color, n=22):
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(120, 380)
            life = random.uniform(0.35, 0.75)
            self.items.append([pos[0], pos[1], math.cos(a) * sp, math.sin(a) * sp - 100,
                               life, life, color, random.randint(2, 4)])

    def update_draw(self, img, dt, glow=None):
        alive = []
        for p in self.items:
            p[4] -= dt
            if p[4] <= 0:
                continue
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += 380 * dt
            p[2] *= 0.96
            f = p[4] / p[5]
            c = (int(p[0]), int(p[1]))
            col = dim(p[6], 0.35 + 0.65 * f)
            cv2.circle(img, c, int(p[7] * (0.6 + f)), col, 1 if p[7] > 3 else -1, cv2.LINE_AA)
            if glow is not None:
                glow.circle(c, p[7] * 2, col, -1)
            alive.append(p)
        self.items = alive


class Ripples:
    def __init__(self):
        self.items = []   # (x, y, t0, color)

    def add(self, pos, color, now):
        self.items.append((pos[0], pos[1], now, color))

    def draw(self, img, now, glow=None, duration=0.5):
        alive = []
        for x, y, t0, color in self.items:
            t = (now - t0) / duration
            if t >= 1:
                continue
            r = int(25 + 120 * t)
            col = dim(color, 1 - t)
            cv2.circle(img, (x, y), r, col, max(int(3 * (1 - t)), 1), cv2.LINE_AA)
            if glow is not None:
                glow.circle((x, y), r, col, 12)
            alive.append((x, y, t0, color))
        self.items = alive


class NoteTrail:
    """Lauf-Band: gespielte Noten wandern als leuchtende Kapseln nach links."""

    def __init__(self, seconds=6.0):
        self.seconds = seconds
        self.segments = []   # [note, t_start, t_end or None]

    def update(self, sounding, now):
        cur = self.segments[-1] if self.segments and self.segments[-1][2] is None else None
        if cur and cur[0] != sounding:
            cur[2] = now
            cur = None
        if sounding and cur is None:
            self.segments.append([sounding, now, None])
        self.segments = [s for s in self.segments if s[2] is None or now - s[2] < self.seconds]

    def draw(self, img, now, rect, glow=None):
        x1, y1, x2, y2 = rect
        rows = len(NOTE_ORDER)
        rh = (y2 - y1) / rows
        speed = (x2 - x1) / self.seconds
        cv2.line(img, (x2, y1), (x2, y2), dim(T.TEXT_DIM, 0.6), 1, cv2.LINE_AA)
        th = max(int(rh * 0.6), 2)
        for note, ts, te in self.segments:
            r = NOTE_ORDER.index(note)
            yc = int(y2 - (r + 0.5) * rh)
            xa = max(int(x2 - (now - ts) * speed), x1 + th)
            xb = int(x2 - (now - (te if te else now)) * speed)
            if xb <= x1 + th:
                continue
            col = NOTE_COLORS[note]
            xb = max(xb, xa)
            cv2.line(img, (xa, yc), (xb, yc), col, th, cv2.LINE_AA)
            if glow is not None:
                glow.line((xa, yc), (xb, yc), col, th * 3)
            if te is None:
                cv2.circle(img, (xb, yc), th, (255, 255, 255), -1, cv2.LINE_AA)


# ------------------------------------------------------------------ Lichtspuren
class FingerTrails:
    """Leuchtende Schweife hinter den Fingerspitzen (wie Lichtmalerei)."""

    def __init__(self, seconds=0.6):
        self.seconds = seconds
        self.points = {}      # key -> [(t, (x, y), color)]

    def add(self, key, pos, color, now):
        pts = self.points.setdefault(key, [])
        if pts and math.dist(pts[-1][1], pos) < 2:
            return
        pts.append((now, pos, color))

    def draw(self, img, glow, now):
        for key in list(self.points):
            pts = [p for p in self.points[key] if now - p[0] < self.seconds]
            self.points[key] = pts
            for (t0, p0, _c0), (t1, p1, c1) in zip(pts, pts[1:]):
                f = max(0.0, 1.0 - (now - t1) / self.seconds)
                if f <= 0:
                    continue
                col = dim(c1, 0.25 + 0.75 * f)
                w = max(int(1 + 5 * f), 1)
                cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, w, cv2.LINE_AA)
                if glow is not None:
                    glow.line(p0, p1, col, w * 4)

    def clear(self):
        self.points.clear()


# ------------------------------------------------------------------ Musik-Visuals
class MusicVisuals:
    """Reagiert auf den Klang: pulsierender Hintergrund-Schimmer und Wellen-Ring um die Hand."""

    def __init__(self):
        self.level = 0.0

    def draw_background(self, img, glow, engine, color, now):
        h, w = img.shape[:2]
        self.level = 0.8 * self.level + 0.2 * min(engine.level * 3.0, 1.0)
        pulse = engine.beat_pulse(now)
        # großer, weicher Schimmer in der Mitte (nur auf der Glow-Ebene -> kostet fast nichts)
        strength = 0.25 * self.level + 0.15 * pulse
        if strength > 0.03:
            c = (w // 2, int(h * 0.45))
            r0 = min(w, h) * (0.34 + 0.05 * pulse)
            for k in range(6):                       # weicher Verlauf aus Ringen
                f = (k + 1) / 6
                glow.circle(c, int(r0 * (1.0 - 0.14 * k)), dim(color, strength * f * 0.6), -1)
        # (Die früheren Lichtwellen-Streifen pro Schlag sind entfernt – sie wirkten unruhig.)

    def draw_wave_ring(self, img, glow, center, color, base_r=95):
        """Die echte Schallwelle als Ring um die Hand."""
        wave = getattr(self, "_wave", None)
        if wave is None:
            return
        n = len(wave)
        if n < 8:
            return
        amp = 28.0
        w = np.convolve(np.asarray(wave, np.float32), np.ones(5) / 5, mode="same")   # glätten
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n
            r = base_r + amp * float(w[i]) * math.sin(math.pi * i / n) ** 0.5   # Naht schließen
            pts.append((int(center[0] + math.cos(a) * r), int(center[1] + math.sin(a) * r)))
        arr = np.array(pts, np.int32)
        cv2.polylines(img, [arr], True, color, 2, cv2.LINE_AA)
        for p0, p1 in zip(pts[::4], pts[4::4] + pts[:1]):
            glow.line(p0, p1, dim(color, 0.6), 8)

    def set_wave(self, wave):
        self._wave = wave
