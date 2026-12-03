"""
Einstellungs-Fenster für Hand Music (Bedienung mit der Maus).

    Öffnen/Schließen:  Zahnrad oben rechts anklicken, Taste TAB oder E

    Links:   Instrument-Kategorien
    Rechts:  Instrumente der gewählten Kategorie
    Reiter:  Instrumente (Kategorie, Instrument, Klang, Hall, Oktave)
             Musik (Tonleiter, Grundton, Begleitung, Stil, Tempo, Lautstärke)
             Ansicht (Hintergrund, Lichtspuren, Musik-Visuals)
"""

import cv2

import theme as T
import ui
from effects import STAGE_LABELS, STAGE_MODES
from instruments import CATEGORIES
from music import SCALE_LABELS, SCALE_ORDER, STYLE_ORDER

TABS = [("instrumente", "Instruments"), ("musik", "Music"), ("ansicht", "Display")]

# Layout in Koordinaten des Fensters (feste Größe, wird auf der Arbeitsfläche zentriert)
BOX_W, BOX_H = 880, 648
BOX = (0, 0, BOX_W, BOX_H)
CAT_X, CAT_Y, CAT_W, CAT_H = 24, 76, 210, 50
GRID_X, GRID_Y, TILE_W, TILE_H, GAP = 256, 76, 194, 96, 10


def gear_icon(img, c, r, color, t=2):
    """Zahnrad als Kontur-Icon."""
    import math
    cv2.circle(img, c, int(r * 0.45), color, t, cv2.LINE_AA)
    for k in range(8):
        a = k * math.pi / 4
        p1 = (int(c[0] + math.cos(a) * r * 0.72), int(c[1] + math.sin(a) * r * 0.72))
        p2 = (int(c[0] + math.cos(a) * r), int(c[1] + math.sin(a) * r))
        cv2.line(img, p1, p2, color, t + 2, cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.75), color, t, cv2.LINE_AA)


def _inside(r, x, y):
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


class SettingsPanel:
    def __init__(self):
        self.is_open = False
        self.view_cat = 0          # angezeigte Kategorie (zum Stöbern)
        self.tab = "instrumente"
        self.mouse = (-1, -1)
        self._clicks = []
        self._regions = []         # [(rect, action, value)]
        self.gear_rect = (0, 0, 0, 0)
        self.origin = (40, 36)      # linke obere Ecke des Fensters auf der Arbeitsfläche

    def _local(self, x, y):
        return x - self.origin[0], y - self.origin[1]

    # ------------------------------------------------------------ Maus
    def on_mouse(self, event, x, y, _flags, _param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._clicks.append((x, y))

    def pop_actions(self):
        """Übersetzt die Klicks seit dem letzten Bild in Aktionen [(aktion, wert)]."""
        actions = []
        for x, y in self._clicks:
            if not self.is_open:
                if _inside(self.gear_rect, x, y):
                    actions.append(("open", None))
                continue
            x, y = self._local(x, y)
            hit = next(((a, v) for r, a, v in self._regions if _inside(r, x, y)), None)
            if hit:
                if hit[0] == "view_cat":
                    self.view_cat = hit[1]
                elif hit[0] == "tab":
                    self.tab = hit[1]
                else:
                    actions.append(hit)
            elif not _inside(BOX, x, y):
                actions.append(("close", None))
        self._clicks.clear()
        return actions

    def toggle(self, cur_cat=None):
        self.is_open = not self.is_open
        if self.is_open and cur_cat is not None:
            self.view_cat = cur_cat

    # ------------------------------------------------------------ Zeichnen
    def _hover(self, rect):
        return _inside(rect, *self._local(*self.mouse))

    def _chip(self, img, glow, rect, label, active, color):
        hov = self._hover(rect)
        p1, p2 = rect[:2], rect[2:]
        r = (rect[3] - rect[1]) // 2
        if active:
            T.rrect(img, p1, p2, r, T.mix(T.CARD, color, 0.35), -1)
            T.rrect(img, p1, p2, r, color, 2)
            glow.rrect(p1, p2, r, color, 8)
        else:
            T.rrect(img, p1, p2, r, T.mix(T.CARD, color, 0.08), -1)
            T.rrect(img, p1, p2, r, color if hov else T.dim(color, 0.45), 1 if not hov else 2)
        tw, th = ui.text_size(label, 0.55, 1)
        ui.text(img, label, ((p1[0] + p2[0] - tw) // 2, (p1[1] + p2[1] + th) // 2), 0.55,
                T.TEXT if active or hov else T.TEXT_DIM, 1)

    # ------------------------------------------------------------ Bausteine
    def _toggle(self, img, glow, r, on, color, action):
        T.rrect(img, r[:2], r[2:], 17, T.mix(T.CARD, color, 0.4 if on else 0.05), -1)
        T.rrect(img, r[:2], r[2:], 17, color if on else T.TEXT_FAINT, 2)
        knob = (r[2] - 17, r[1] + 17) if on else (r[0] + 17, r[1] + 17)
        cv2.circle(img, knob, 11, color if on else T.TEXT_DIM, -1, cv2.LINE_AA)
        if on:
            glow.rrect(r[:2], r[2:], 17, color, 8)
        self._regions.append((r, action, None))

    def _stepper(self, img, glow, x, y, value, color, action, width=90):
        rm = (x, y, x + 34, y + 34)
        rp = (x + 44 + width, y, x + 78 + width, y + 34)
        self._chip(img, glow, rm, "-", False, color)
        self._chip(img, glow, rp, "+", False, color)
        tw, _ = ui.text_size(value, 0.65, 2)
        ui.text(img, value, (x + 39 + width // 2 - tw // 2, y + 25), 0.65, T.TEXT, 2)
        self._regions += [(rm, action, -1), (rp, action, +1)]

    def _label(self, img, text, x, y):
        ui.text(img, text, (x, y + 23), 0.55, T.TEXT_FAINT, 1)

    # ------------------------------------------------------------ Zeichnen
    def draw(self, canvas, canvas_glow, state):
        """state: dict mit cat, inst, fonts, font, reverb, octave, stage, scale, key_name,
        groove, groove_ok, style, bpm, gvol, trails, visuals"""
        self._regions = []
        H, W = canvas.shape[:2]
        T.rrect_alpha(canvas, (0, 0), (W - 1, H - 1), 0, (20, 2, 3), 0.55)
        ox, oy = (W - BOX_W) // 2, (H - BOX_H) // 2
        self.origin = (ox, oy)
        img = canvas[oy:oy + BOX_H + 1, ox:ox + BOX_W + 1]      # Zeichnen im Teilbereich
        glow = T.OffsetGlow(canvas_glow, ox, oy)
        p1, p2 = BOX[:2], (BOX_W - 1, BOX_H - 1)
        T.rrect(img, p1, p2, 26, (46, 8, 10), -1)
        T.rrect(img, p1, p2, 26, T.dim(T.BLUE, 0.6), 2)
        glow.rrect(p1, p2, 26, T.dim(T.BLUE, 0.5), 10)
        ui.text(img, "Settings", (CAT_X, 48), 1.0, T.TEXT, 2)

        # Reiter
        x = 300
        for tab, label in TABS:
            wdt = ui.text_size(label, 0.55, 1)[0] + 34
            r = (x, 22, x + wdt, 56)
            self._chip(img, glow, r, label, tab == self.tab, T.BLUE)
            self._regions.append((r, "tab", tab))
            x += wdt + 8

        # Schließen-Knopf
        c = (BOX_W - 40, 38)
        cr = (c[0] - 18, c[1] - 18, c[0] + 18, c[1] + 18)
        col = T.TEXT if self._hover(cr) else T.TEXT_DIM
        cv2.circle(img, c, 18, col, 2, cv2.LINE_AA)
        cv2.line(img, (c[0] - 7, c[1] - 7), (c[0] + 7, c[1] + 7), col, 2, cv2.LINE_AA)
        cv2.line(img, (c[0] + 7, c[1] - 7), (c[0] - 7, c[1] + 7), col, 2, cv2.LINE_AA)
        self._regions.append((cr, "close", None))

        if self.tab == "instrumente":
            self._draw_instruments(img, glow, state)
        elif self.tab == "musik":
            self._draw_music(img, glow, state)
        else:
            self._draw_view(img, glow, state)

        ui.text(img, "TAB / E to close", (CAT_X, BOX_H - 18), 0.45, T.TEXT_FAINT, 1)

    def _draw_instruments(self, img, glow, state):
        # Kategorien
        for i, cat in enumerate(CATEGORIES):
            r = (CAT_X, CAT_Y + i * (CAT_H + 6), CAT_X + CAT_W, CAT_Y + i * (CAT_H + 6) + CAT_H)
            col = cat["color"]
            viewing, current = i == self.view_cat, i == state["cat"]
            hov = self._hover(r)
            if viewing:
                T.rrect(img, r[:2], r[2:], 14, T.mix(T.CARD, col, 0.3), -1)
                T.rrect(img, r[:2], r[2:], 14, col, 2)
                glow.rrect(r[:2], r[2:], 14, col, 8)
            else:
                T.rrect(img, r[:2], r[2:], 14, T.mix(T.CARD, col, 0.06), -1)
                T.rrect(img, r[:2], r[2:], 14, col if hov else T.dim(col, 0.4), 1)
            cy = (r[1] + r[3]) // 2
            cv2.circle(img, (r[0] + 22, cy), 7 if current else 5, col, -1 if current else 2, cv2.LINE_AA)
            ui.text(img, cat["name"], (r[0] + 40, cy + 7), 0.62, T.TEXT if viewing or hov else T.TEXT_DIM, 1)
            self._regions.append((r, "view_cat", i))

        # Instrumente der angezeigten Kategorie
        cat = CATEGORIES[self.view_cat]
        col = cat["color"]
        for j, (name, prog) in enumerate(cat["items"]):
            cx, cy = j % 3, j // 3
            x0 = GRID_X + cx * (TILE_W + GAP)
            y0 = GRID_Y + cy * (TILE_H + GAP)
            r = (x0, y0, x0 + TILE_W, y0 + TILE_H)
            sel = self.view_cat == state["cat"] and j == state["inst"]
            hov = self._hover(r)
            if sel:
                T.rrect(img, r[:2], r[2:], 18, T.mix(T.CARD, col, 0.35), -1)
                T.rrect(img, r[:2], r[2:], 18, col, 3)
                glow.rrect(r[:2], r[2:], 18, col, 12)
            else:
                T.rrect(img, r[:2], r[2:], 18, T.mix(T.CARD, col, 0.1 if hov else 0.04), -1)
                T.rrect(img, r[:2], r[2:], 18, col if hov else T.dim(col, 0.45), 2 if hov else 1)
            ui.text(img, str(j + 1), (r[0] + 14, r[1] + 26), 0.5, T.dim(col, 0.9), 1)
            tw, _ = ui.text_size(name, 0.7, 2)
            ui.text(img, name, ((r[0] + r[2] - tw) // 2, r[1] + 60), 0.7, T.TEXT if sel or hov else T.TEXT_DIM, 2)
            self._regions.append((r, "instrument", (self.view_cat, j)))

        y = GRID_Y + 3 * (TILE_H + GAP) + 26
        self._label(img, "Sound", GRID_X, y)
        x = GRID_X + 80
        for i, name in enumerate(state["fonts"]):
            r = (x, y, x + 140, y + 34)
            self._chip(img, glow, r, name, i == state["font"], T.CYAN)
            self._regions.append((r, "font", i))
            x += 150
        self._label(img, "Reverb", x + 20, y)
        self._toggle(img, glow, (x + 70, y, x + 140, y + 34), state["reverb"], T.GREEN, "reverb")
        y += 52
        self._label(img, "Octave", GRID_X, y)
        ov = f"{state['octave']:+d}" if state["octave"] else "0"
        self._stepper(img, glow, GRID_X + 80, y, ov, T.ROSE, "octave", 56)

    def _draw_music(self, img, glow, state):
        x0, y = CAT_X + 10, 100
        ui.text(img, "Scale", (x0, y), 0.75, T.AMBER, 2)
        ui.text(img, "the 8 hand signs play the notes of this scale - so everything fits the backing track",
                (x0, y + 26), 0.48, T.TEXT_FAINT, 1)
        y += 44
        x = x0
        for name in SCALE_ORDER:
            label = SCALE_LABELS[name]
            wdt = ui.text_size(label, 0.55, 1)[0] + 34
            r = (x, y, x + wdt, y + 36)
            self._chip(img, glow, r, label, name == state["scale"], T.AMBER)
            self._regions.append((r, "scale", name))
            x += wdt + 10
        y += 56
        self._label(img, "Key", x0, y)
        self._stepper(img, glow, x0 + 110, y, state["key_name"], T.AMBER, "key", 70)
        ui.text(img, "Notes: " + "  ".join(state["labels"]), (x0 + 330, y + 23), 0.55, T.TEXT_DIM, 1)

        y += 74
        ui.text(img, "Backing track", (x0, y), 0.75, T.PINK, 2)
        if not state["groove_ok"]:
            ui.text(img, "(SoundFont only)", (x0 + 170, y), 0.5, T.TEXT_FAINT, 1)
        y += 20
        self._label(img, "On / Off", x0, y)
        self._toggle(img, glow, (x0 + 110, y, x0 + 180, y + 34), state["groove"], T.PINK, "groove")
        ui.text(img, "Key G", (x0 + 196, y + 23), 0.45, T.TEXT_FAINT, 1)
        y += 52
        self._label(img, "Style", x0, y)
        x = x0 + 110
        for name in STYLE_ORDER:
            wdt = ui.text_size(name, 0.55, 1)[0] + 34
            r = (x, y, x + wdt, y + 36)
            self._chip(img, glow, r, name, name == state["style"], T.PINK)
            self._regions.append((r, "style", name))
            x += wdt + 10
        y += 52
        self._label(img, "Tempo", x0, y)
        self._stepper(img, glow, x0 + 110, y, f"{state['bpm']} BPM", T.PINK, "bpm", 100)
        y += 52
        self._label(img, "Volume", x0, y)
        self._stepper(img, glow, x0 + 110, y, f"{int(state['gvol'] * 100)} %", T.PINK, "gvol", 100)

    def _draw_view(self, img, glow, state):
        x0, y = CAT_X + 10, 100
        ui.text(img, "Background", (x0, y), 0.75, T.CYAN, 2)
        y += 20
        x = x0
        for m in STAGE_MODES:
            label = STAGE_LABELS[m]
            wdt = ui.text_size(label, 0.55, 1)[0] + 34
            r = (x, y, x + wdt, y + 36)
            self._chip(img, glow, r, label, m == state["stage"], T.CYAN)
            self._regions.append((r, "stage", m))
            x += wdt + 10
        y += 80
        ui.text(img, "Effects", (x0, y), 0.75, T.ROSE, 2)
        y += 20
        self._label(img, "Light trails", x0, y)
        self._toggle(img, glow, (x0 + 170, y, x0 + 240, y + 34), state["trails"], T.ROSE, "trails")
        ui.text(img, "glowing trails behind your fingertips", (x0 + 260, y + 23), 0.48, T.TEXT_FAINT, 1)
        y += 52
        self._label(img, "Music visuals", x0, y)
        self._toggle(img, glow, (x0 + 170, y, x0 + 240, y + 34), state["visuals"], T.ROSE, "visuals")
        ui.text(img, "background pulses, sound wave around the hand", (x0 + 260, y + 23), 0.48, T.TEXT_FAINT, 1)
