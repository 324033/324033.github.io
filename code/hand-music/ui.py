"""Zeichen-Funktionen (OpenCV) für Hand Music."""

import cv2
import numpy as np

from finger_signs import NOTE_TO_PATTERN
from sound_engine import NOTE_ORDER

FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_S = cv2.FONT_HERSHEY_SIMPLEX

# Farben (BGR)
BG = (32, 25, 25)
PANEL = (40, 30, 30)
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
DARK = (90, 90, 90)
YELLOW = (0, 210, 255)
GREEN = (90, 220, 60)
RIGHT_COLOR = (0, 140, 255)   # Orange – rechte Hand (Note)
LEFT_COLOR = (230, 200, 0)    # Cyan   – linke Hand (Auslöser)

PALM_BONES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
FINGER_BONES = {
    0: [(1, 2), (2, 3), (3, 4)],
    1: [(5, 6), (6, 7), (7, 8)],
    2: [(9, 10), (10, 11), (11, 12)],
    3: [(13, 14), (14, 15), (15, 16)],
    4: [(17, 18), (18, 19), (19, 20)],
}
TIPS = [4, 8, 12, 16, 20]


# ------------------------------------------------------------------ Grundformen
def panel(img, x1, y1, x2, y2, color=PANEL, alpha=0.75):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


# ------------------------------------------------------------------ Schriften
# Echte TrueType-Schriften (OpenCV 5) – deutlich schärfer als die Vektor-Schriften.
#   sans  = Segoe UI (Fließtext, Knöpfe)       serif = Georgia Bold (Titel, große Noten)
#   mono  = Consolas (kleine Labels)
FONT_FILES = {
    "sans": "C:/Windows/Fonts/segoeui.ttf",
    "sans_bold": "C:/Windows/Fonts/segoeuib.ttf",
    "serif": "C:/Windows/Fonts/georgiab.ttf",
    "serif_italic": "C:/Windows/Fonts/georgiaz.ttf",
    "mono": "C:/Windows/Fonts/consola.ttf",
    "mono_bold": "C:/Windows/Fonts/consolab.ttf",
}
_faces = {}
PX_PER_SCALE = 30          # Umrechnung der alten Schriftgröße (scale) in Pixel


def face(name):
    """FontFace laden (einmalig); None, wenn nicht verfügbar -> Rückfall auf Vektor-Schrift."""
    if name not in _faces:
        try:
            _faces[name] = cv2.FontFace(FONT_FILES.get(name, name))
        except Exception:  # noqa: BLE001
            try:
                _faces[name] = cv2.FontFace("sans")
            except Exception:  # noqa: BLE001
                _faces[name] = None
    return _faces[name]


def text(img, s, org, scale=0.7, color=WHITE, thickness=1, font=FONT, family=None):
    """Text zeichnen. org = linke Grundlinie. scale wie bei den alten OpenCV-Schriften."""
    f = face(family or ("sans_bold" if thickness >= 2 else "sans"))
    if f is None:
        cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, color, thickness, cv2.LINE_AA)
        return
    cv2.putText(img, s, (int(org[0]), int(org[1])), color, f, max(int(scale * PX_PER_SCALE), 6))


def text_size(s, scale=0.7, thickness=1, font=FONT, family=None):
    f = face(family or ("sans_bold" if thickness >= 2 else "sans"))
    if f is None:
        return cv2.getTextSize(s, font, scale, thickness)[0]
    x, y, w, h = cv2.getTextSize((0, 0), s, (0, 0), f, max(int(scale * PX_PER_SCALE), 6))
    return w, int(scale * PX_PER_SCALE * 0.72)


def text_px(img, s, org, size, color, family="sans", align="left"):
    """Text mit Pixelgröße und Schriftfamilie; align = left | center | right."""
    f = face(family)
    if f is None:
        sc = size / PX_PER_SCALE
        w = cv2.getTextSize(s, FONT, sc, 1)[0][0]
    else:
        w = cv2.getTextSize((0, 0), s, (0, 0), f, int(size))[2]
    x = org[0] - (w // 2 if align == "center" else w if align == "right" else 0)
    if f is None:
        cv2.putText(img, s, (int(x), int(org[1])), FONT, size / PX_PER_SCALE, color, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, s, (int(x), int(org[1])), color, f, int(size))
    return w


def width_px(s, size, family="sans"):
    f = face(family)
    if f is None:
        return cv2.getTextSize(s, FONT, size / PX_PER_SCALE, 1)[0][0]
    return cv2.getTextSize((0, 0), s, (0, 0), f, int(size))[2]


def text_mono(img, s, org, size, color, spacing=0.35, align="left", bold=False):
    """Gesperrte Monospace-Schrift für kleine Labels (z. B. "J E T Z T  S P I E L T")."""
    adv = size * (0.55 + spacing)
    w = int(adv * len(s) - size * spacing)
    x = org[0] - (w // 2 if align == "center" else w if align == "right" else 0)
    fam = "mono_bold" if bold else "mono"
    f = face(fam)
    for i, ch in enumerate(s):
        if ch == " ":
            continue
        px = int(x + i * adv)
        if f is None:
            cv2.putText(img, ch, (px, int(org[1])), FONT_S, size / PX_PER_SCALE, color, 1, cv2.LINE_AA)
        else:
            cv2.putText(img, ch, (px, int(org[1])), color, f, int(size))
    return w


def present(window, canvas):
    """Bild in exakter Fenstergröße anzeigen (weich skaliert statt pixelig).
    Gibt den Faktor Fenster -> Arbeitsfläche zurück (für Mauskoordinaten)."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(window)
    except cv2.error:
        ww, wh = canvas.shape[1], canvas.shape[0]
    ch, cw = canvas.shape[:2]
    if ww > 0 and wh > 0 and (ww, wh) != (cw, ch):
        # Verkleinern: INTER_AREA (glatt), Vergrößern: bikubisch (deutlich schärfer als linear)
        interp = cv2.INTER_AREA if ww < cw else cv2.INTER_CUBIC
        cv2.imshow(window, cv2.resize(canvas, (ww, wh), interpolation=interp))
        return cw / ww, ch / wh
    cv2.imshow(window, canvas)
    return 1.0, 1.0


def label(img, s, org, color, scale=0.6):
    tw, th = text_size(s, scale)
    x, y = org
    panel(img, x, y - th - 10, x + tw + 12, y + 4, alpha=0.85)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + 4), color, 1)
    text(img, s, (x + 6, y - 4), scale, color)


def corners(img, x1, y1, x2, y2, color, length=20, t=3):
    for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, t, cv2.LINE_AA)


# ------------------------------------------------------------------ Ladebildschirm
def loading_screen(window, status, progress, hint, title="Hand Music"):
    import theme as T

    try:
        _, _, ww, wh = cv2.getWindowImageRect(window)
    except cv2.error:
        ww, wh = 1280, 720
    w, h = T.canvas_size(ww, wh)
    img = T.background(w, h)
    glow = T.Glow(w, h)
    cx, cy = w // 2, h // 2
    text_mono(img, "L A D E N", (cx, cy - 92), 13, T.CYAN, align="center")
    text_px(img, title, (cx, cy - 30), 64, T.TEXT, "serif", "center")
    text_px(img, status, (cx, cy + 22), 22, T.CYAN, "sans", "center")
    x0, y0, bw, bh = cx - 220, cy + 46, 440, 10
    T.rrect(img, (x0, y0), (x0 + bw, y0 + bh), 5, T.CARD, -1)
    xe = x0 + max(int(bw * max(0.0, min(progress, 1.0))), 10)
    T.rrect(img, (x0, y0), (xe, y0 + bh), 5, T.CYAN, -1)
    glow.rrect((x0, y0), (xe, y0 + bh), 5, T.CYAN, 10)
    text_px(img, hint, (cx, cy + 90), 16, T.TEXT_FAINT, "sans", "center")
    glow.apply(img)
    present(window, img)
    return cv2.waitKey(30) & 0xFF


# ------------------------------------------------------------------ Hand
def hand_box(img, hand, pad=20):
    h, w = img.shape[:2]
    xs = [int(x * w) for x, _ in hand.landmarks]
    ys = [int(y * h) for _, y in hand.landmarks]
    return (max(min(xs) - pad, 0), max(min(ys) - pad, 0),
            min(max(xs) + pad, w - 1), min(max(ys) + pad, h - 1))


def draw_hand(img, hand, color, states=None, caption=None, top_margin=100):
    """Zeichnet das Handskelett. Mit `states` werden gestreckte Finger hell,
    gebeugte Finger grau dargestellt."""
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in hand.landmarks]
    for a, b in PALM_BONES:
        cv2.line(img, pts[a], pts[b], color, 3, cv2.LINE_AA)
    for f, bones in FINGER_BONES.items():
        on = states is None or states[f]
        c = color if on else DARK
        for a, b in bones:
            cv2.line(img, pts[a], pts[b], c, 4 if on else 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if i in TIPS:
            f = TIPS.index(i)
            on = states is None or states[f]
            cv2.circle(img, p, 10 if on else 6, WHITE if on else GRAY, -1, cv2.LINE_AA)
            cv2.circle(img, p, 10 if on else 6, color if on else DARK, 3, cv2.LINE_AA)
        else:
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
    x1, y1, x2, y2 = hand_box(img, hand)
    corners(img, x1, y1, x2, y2, color)
    if caption:
        # Über der Hand, oder darunter, wenn oben die Statusleiste im Weg ist
        y = y1 - 8 if y1 - 8 >= top_margin else min(y2 + 30, img.shape[0] - 10)
        label(img, caption, (x1, y), color)


# ------------------------------------------------------------------ Zeichen-Symbol
_icon_cache = {}
_ICON_K = 3                     # Supersampling: in 3-facher Größe zeichnen, dann glatt verkleinern


def _render_sign_icon(pattern, size, color, fill):
    """Handzeichen als zusammenhängende Hand-Silhouette (rechte Hand, Handfläche zur Kamera).
    Gibt (Farbbild, Alpha 0..1, Ursprung x, Ursprung y) zurück; Ursprung = Mitte Oberkante Handfläche."""
    K = _ICON_K
    u = size * K                                  # Pixel pro Einheit (hochaufgelöst)
    x_min, x_max, y_min, y_max = -34, 24, -34, 34  # Zeichenbereich in Einheiten
    W, H = int((x_max - x_min) * u), int((y_max - y_min) * u)

    def P(x, y):
        return (int((x - x_min) * u), int((y - y_min) * u))

    mask = np.zeros((H, W), np.uint8)

    def capsule(m, a, b, width, val=255):
        cv2.line(m, P(*a), P(*b), val, max(int(width * u), 1), cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(m, P(*p), max(int(width * u / 2), 1), val, -1, cv2.LINE_AA)

    # Handfläche (leicht abgerundet, unten etwas schmaler)
    palm = [(-17, 2), (17, 2), (16, 20), (11, 29), (-11, 29), (-16, 20)]
    cv2.fillPoly(mask, [np.array([P(x, y) for x, y in palm], np.int32)], 255, cv2.LINE_AA)
    cv2.circle(mask, P(-10, 9), int(8 * u), 255, -1, cv2.LINE_AA)
    cv2.circle(mask, P(10, 9), int(8 * u), 255, -1, cv2.LINE_AA)

    fingers_x = (-12.5, -4.2, 4.2, 12.3)          # Zeige, Mittel, Ring, Klein
    lengths = (26, 30, 27, 21)
    bent = []
    for i, fx in enumerate(fingers_x):
        if pattern[i + 1]:
            capsule(mask, (fx, 4), (fx, -lengths[i]), 7.4)
        else:
            bent.append(fx)
            capsule(mask, (fx, 6), (fx, -3), 7.4)  # eingerollter Finger: kurzer Knöchel
    if pattern[0]:
        capsule(mask, (-14, 20), (-29, 3), 8.2)   # Daumen abgespreizt
    else:
        capsule(mask, (-15, 20), (-17, 10), 8.2)  # Daumen angelegt

    stroke = max(1.7 * u, 2.0)
    col = np.zeros((H, W, 3), np.uint8)
    col[:] = fill
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    alpha = mask.copy()
    cv2.drawContours(alpha, contours, -1, 255, int(stroke), cv2.LINE_AA)
    cv2.drawContours(col, contours, -1, color, int(stroke), cv2.LINE_AA)

    # Details innen: eingerollte Finger und angelegter Daumen als feine Linien
    thin = max(int(stroke * 0.7), 1)
    for fx in bent:
        cv2.ellipse(col, P(fx, 6), (int(3.2 * u), int(2.6 * u)), 0, 180, 360, color, thin, cv2.LINE_AA)

    w, h = max(int(W / K), 1), max(int(H / K), 1)
    col = cv2.resize(col, (w, h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    return col, a, int(-x_min * size), int(-y_min * size)


def draw_sign_icon(img, cx, cy, pattern, size=1.0, color=RIGHT_COLOR, fill=None):
    """Handzeichen-Icon zeichnen. cx = Mitte, cy = Oberkante der Handfläche.
    Gestreckte Finger lang, eingerollte als Knöchel. Wird zwischengespeichert."""
    import theme as T

    fill = T.CARD if fill is None else fill
    key = (tuple(int(p) for p in pattern), round(size, 2), tuple(color), tuple(fill))
    if key not in _icon_cache:
        if len(_icon_cache) > 400:
            _icon_cache.clear()
        _icon_cache[key] = _render_sign_icon(pattern, size, tuple(int(c) for c in color), tuple(int(c) for c in fill))
    col, a, ox, oy = _icon_cache[key]
    h, w = col.shape[:2]
    x0, y0 = int(cx) - ox, int(cy) - oy
    H, W = img.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    ex, ey = min(w, W - x0), min(h, H - y0)
    if ex <= sx0 or ey <= sy0:
        return
    roi = img[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
    aa = a[sy0:ey, sx0:ex]
    roi[:] = (roi * (1 - aa) + col[sy0:ey, sx0:ex] * aa).astype(np.uint8)


LEGEND_HEIGHT = 156
LEGEND_CELL = 104   # feste Kartenbreite – die Leiste wird zentriert statt gestreckt
CARD_W, CARD_H = 94, 132
SOLFEGE = ["DO", "RE", "MI", "FA", "SOL", "LA", "TI", "DO'"]
_legend_cache = {}


def legend_span(w):
    """x-Bereich (Anfang, Ende) der zentrierten Zeichen-Leiste."""
    total = LEGEND_CELL * len(NOTE_ORDER)
    x0 = max((w - total) // 2, 0)
    return x0, x0 + total


def legend_centers(w):
    x0, _ = legend_span(w)
    return [x0 + i * LEGEND_CELL + LEGEND_CELL // 2 for i in range(len(NOTE_ORDER))]


def _build_legend(w, h, active_note, playing, labels, subs, mark):
    import theme as T

    strip = T.background(w, h)[h - LEGEND_HEIGHT:].copy()
    glow = np.zeros_like(strip)
    top = LEGEND_HEIGHT - CARD_H - 12
    for i, (note, cx) in enumerate(zip(NOTE_ORDER, legend_centers(w))):
        col = T.NOTE_COLORS[note]
        selected = note == active_note
        active = selected and playing
        marked = note == mark and not active
        lift = 6 if active else 0
        p1, p2 = (cx - CARD_W // 2, top - lift), (cx + CARD_W // 2, top + CARD_H - lift)
        if active:
            fill = T.mix(T.CARD, col, 0.32)
            T.rrect(strip, p1, p2, 18, fill, -1)
            T.rrect(strip, p1, p2, 18, col, 3)
            T.rrect(glow, p1, p2, 18, col, 12)
        elif selected or marked:
            fill = T.mix(T.CARD, col, 0.16)
            T.rrect(strip, p1, p2, 18, fill, -1)
            T.rrect(strip, p1, p2, 18, col, 2)
            T.rrect(glow, p1, p2, 18, T.dim(col, 0.55), 8)
        else:
            fill = T.mix(T.CARD, col, 0.07)
            T.rrect(strip, p1, p2, 18, fill, -1)
            T.rrect(strip, p1, p2, 18, T.dim(col, 0.4), 1)
        # farbiger Akzent oben
        cv2.line(strip, (p1[0] + 18, p1[1] + 1), (p2[0] - 18, p1[1] + 1), col, 3, cv2.LINE_AA)
        cv2.line(glow, (p1[0] + 18, p1[1] + 1), (p2[0] - 18, p1[1] + 1), T.dim(col, 0.8), 6, cv2.LINE_AA)
        icol = col if (active or selected or marked) else T.dim(col, 0.85)
        draw_sign_icon(strip, cx, p1[1] + 38, NOTE_TO_PATTERN[note], 1.05, icol, fill)
        draw_sign_icon(glow, cx, p1[1] + 38, NOTE_TO_PATTERN[note], 1.05, T.dim(icol, 0.6 if active else 0.3), (0, 0, 0))
        import theme as _T
        lab = labels[i] if labels else _T.note_name(note)
        text_px(strip, lab, (cx, p1[1] + 104), 38 if len(lab) <= 2 else 30, T.TEXT if active else col, "serif", "center")
        if subs:
            text_mono(strip, subs[i], (cx, p1[1] + 123), 11, T.dim(col, 0.75) if not active else T.TEXT_DIM, 0.2, "center")
    glow = cv2.GaussianBlur(glow, (0, 0), 7)
    cv2.add(strip, glow, dst=strip)
    return strip


def draw_legend(img, active_note=None, y_top=None, playing=True, labels=None, subs=None, mark=None):
    """Tasten-Karten unten: Handzeichen, Notenname, Silbe.
    Klingende Note: gefüllt + Leuchten, gewählt/nächste Note (mark): heller Rahmen."""
    h, w = img.shape[:2]
    labels = tuple(labels) if labels else None
    subs = tuple(subs) if subs else None
    key = (w, h, active_note, bool(playing), labels, subs, mark)
    if key not in _legend_cache:
        if len(_legend_cache) > 60:          # nach Größenänderungen alte Varianten verwerfen
            _legend_cache.clear()
        _legend_cache[key] = _build_legend(w, h, active_note, playing, labels, subs, mark)
    img[h - LEGEND_HEIGHT:] = _legend_cache[key]


def prewarm(w, h, subs=None):
    """Tasten-Karten und Icons vorab rendern (beim Laden), damit es im Spiel nicht ruckelt."""
    import theme as T
    dummy = T.background(w, h)
    for n in list(NOTE_ORDER) + [None]:
        draw_legend(dummy, n, playing=True, subs=subs)
        draw_legend(dummy, n, playing=False, subs=subs)
        draw_legend(dummy, None, playing=False, subs=subs, mark=n)
