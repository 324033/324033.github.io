"""
Fingerzeichen-Erkennung für Hand Music.

Aus den 21 Hand-Landmarks wird bestimmt, welche Finger gestreckt sind.
Das Muster (Daumen, Zeige, Mittel, Ring, Klein) ergibt dann die Note.

Gerechnet wird mit den "World Landmarks" (echte 3D-Koordinaten in Metern),
daher funktioniert die Erkennung unabhängig von Abstand, Bildformat und
(in Grenzen) Drehung der Hand.
"""

import math

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# Landmark-Indizes (MCP = Grundgelenk, PIP = Mittelgelenk, DIP = Endgelenk, TIP = Spitze)
WRIST = 0
FINGER_JOINTS = {          # Finger -> (MCP, PIP, DIP, TIP)
    1: (5, 6, 7, 8),       # Zeigefinger
    2: (9, 10, 11, 12),    # Mittelfinger
    3: (13, 14, 15, 16),   # Ringfinger
    4: (17, 18, 19, 20),   # kleiner Finger
}
THUMB = (1, 2, 3, 4)       # CMC, MCP, IP, TIP

# Muster (Daumen, Zeige, Mittel, Ring, Klein) -> Note
SIGNS = {
    (0, 1, 0, 0, 0): "C",
    (0, 1, 1, 0, 0): "D",
    (0, 1, 1, 1, 0): "E",
    (0, 1, 1, 1, 1): "F",
    (1, 1, 1, 1, 1): "G",
    (1, 0, 0, 0, 0): "A",
    (1, 1, 0, 0, 0): "H",
    (1, 0, 0, 0, 1): "C'",
}
NOTE_TO_PATTERN = {note: pattern for pattern, note in SIGNS.items()}

# Schwellwerte (Grad bzw. Verhältnis). Zwei Werte = Hysterese gegen Flackern:
# ein gestreckter Finger gilt erst bei stärkerer Beugung als gebeugt und umgekehrt.
FINGER_BEND_ON = 45.0    # Beugung < 45°  -> wird gestreckt
FINGER_BEND_OFF = 65.0   # Beugung > 65°  -> wird gebeugt
THUMB_REACH_ON = 0.80    # Abstand Daumenspitze - Mittelfinger-Grundgelenk / Handflächengröße
THUMB_REACH_OFF = 0.65


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dist(a, b):
    return math.dist(a, b)


def _angle(v1, v2):
    """Winkel zwischen zwei Vektoren in Grad (0 = gleiche Richtung)."""
    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class FingerReader:
    """Bestimmt pro Frame die gestreckten Finger einer Hand (mit Hysterese)."""

    def __init__(self):
        self.states = (False,) * 5
        self.debug = {}

    def reset(self):
        self.states = (False,) * 5
        self.debug = {}

    def update(self, world):
        w = world
        palm = _dist(w[WRIST], w[9]) or 1e-6
        prev = self.states
        states = [False] * 5
        debug = {}

        # --- Daumen: Spitze weit weg von der Handmitte und nicht über die Handfläche gelegt
        reach = _dist(w[4], w[9]) / palm
        across = _dist(w[4], w[17]) < _dist(w[2], w[17])   # Spitze näher am kleinen Finger als das Daumengelenk
        threshold = THUMB_REACH_OFF if prev[0] else THUMB_REACH_ON
        states[0] = reach > threshold and not across
        debug[0] = reach

        # --- Andere Finger: Winkel zwischen Grundglied und Rest des Fingers
        for f, (mcp, pip, _dip, tip) in FINGER_JOINTS.items():
            bend = _angle(_sub(w[pip], w[mcp]), _sub(w[tip], w[pip]))
            farther = _dist(w[WRIST], w[tip]) > _dist(w[WRIST], w[pip])
            threshold = FINGER_BEND_OFF if prev[f] else FINGER_BEND_ON
            states[f] = bend < threshold and farther
            debug[f] = bend

        self.states = tuple(states)
        self.debug = debug
        return self.states


def pattern_of(states):
    return tuple(int(s) for s in states)


def note_for(states):
    """Note für ein Finger-Muster oder None (Faust / unbekanntes Zeichen)."""
    return SIGNS.get(pattern_of(states))


def is_fist(states):
    """Faust = keiner der vier Finger gestreckt (Daumen egal)."""
    return not any(states[1:])


class Stabilizer:
    """Gibt einen neuen Wert erst aus, wenn er `frames` Frames in Folge gleich war."""

    def __init__(self, frames=4, initial=None):
        self.frames = frames
        self.value = initial
        self._candidate = initial
        self._count = 0

    def update(self, value):
        if value == self.value:
            self._candidate, self._count = value, 0
            return self.value
        if value == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = value, 1
        if self._count >= self.frames:
            self.value, self._count = value, 0
        return self.value

    def reset(self, value=None):
        self.value = self._candidate = value
        self._count = 0
