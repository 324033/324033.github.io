"""
Übungsmodus für Hand Music – Lieder lernen wie in einem Rhythmusspiel.

Ablauf:  Liedauswahl  ->  Einzählen (1 Takt)  ->  Spielen  ->  Ergebnis

Die Noten des Liedes laufen als Karten mit ihrem Handzeichen von rechts auf die
Ziellinie zu. Wenn eine Karte die Linie erreicht: rechte Hand zeigt das Zeichen,
linke Faust schlägt an.  Bewertung: PERFEKT / GUT / VERPASST, dazu Combo und Punkte.

Bedienung:  Maus (Karten/Knöpfe)  oder Tasten 1-5 = Lied, Enter = Start, ESC = zurück
"""

import json
import math
import os

import cv2

import theme as T
import ui
from finger_signs import NOTE_TO_PATTERN
from songs import CATEGORY_COLORS, SONG_CATEGORIES, SONGS, SPEEDS, songs_in

SCORES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "highscores.json")

# Zeitfenster (Sekunden) – bewusst großzügig, die Handerkennung läuft nur mit ~10 Bildern/s
PERFECT_WIN = 0.20     # so nah an der Linie = PERFEKT
GOOD_WIN = 0.45        # bis so spät (oder früh) = GUT
EARLY_WIN = 0.60       # so früh darf man schon anschlagen und dann halten
LATENCY = 0.22         # Kamera + Erkennung + Entprellung: so viel später kommt ein Anschlag an
COUNT_IN_BEATS = 4

JUDGE_STYLE = {
    "perfect": ("Perfect!", T.GREEN),
    "good": ("Good", T.CYAN),
    "miss": ("Missed", T.CORAL),
    "wrong": ("Wrong sign", T.PINK),
}


def _inside(r, x, y):
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


def star(img, c, r, color, filled, glow=None):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((int(c[0] + math.cos(a) * rr), int(c[1] + math.sin(a) * rr)))
    import numpy as np
    arr = np.array(pts, np.int32)
    if filled:
        cv2.fillPoly(img, [arr], T.mix(T.CARD, color, 0.6), cv2.LINE_AA)
        if glow is not None:
            glow.poly(pts, T.dim(color, 0.6))
    cv2.polylines(img, [arr], True, color if filled else T.TEXT_FAINT, 2, cv2.LINE_AA)


def load_scores():
    try:
        with open(SCORES_FILE, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    from songs import OLD_SPEEDS, OLD_TITLES
    scores = {}
    for key, val in raw.items():                   # alte deutsche Namen auf die neuen umschreiben
        title, _, speed = key.partition("|")
        new = f"{OLD_TITLES.get(title, title)}|{OLD_SPEEDS.get(speed, speed)}"
        if val.get("score", 0) >= scores.get(new, {}).get("score", -1):
            scores[new] = val
    return scores


def save_scores(scores):
    try:
        with open(SCORES_FILE, "w", encoding="utf-8") as f:
            json.dump(scores, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


class PracticeMode:
    def __init__(self):
        self.state = "category"        # category | select | play | result
        self.category = SONG_CATEGORIES[0][0]
        self.song_i = 0
        self.speed_i = 1
        self.use_song_inst = False     # False = eigenes Instrument (Start: Sweep), True = passend zum Lied
        self.scores = load_scores()
        self._regions = []
        self.notes = []                # dicts: note, t, dur, judged
        self.popups = []               # (t, text, color)
        self._saved = None
        self.target_note = None

    # ------------------------------------------------------------ Steuerung
    @property
    def is_playing(self):
        return self.state == "play"

    def _key(self):
        return f"{SONGS[self.song_i]['title']}|{SPEEDS[self.speed_i][0]}"

    def start(self, engine, now):
        song = SONGS[self.song_i]
        self.bpm = int(song["bpm"] * SPEEDS[self.speed_i][1])
        spb = 60.0 / self.bpm
        self._saved = dict(scale=engine.scale, key=engine.key, octave=engine.octave,
                           groove=engine.groove_on, style=engine.groove_style, bpm=engine.bpm,
                           program=engine.program, program_name=engine.program_name)
        engine.set_scale("Dur")
        engine.set_key(0)
        engine.set_octave(0)
        if self.use_song_inst and "instrument" in song:     # passendes Instrument zum Lied
            name, prog = song["instrument"]
            engine.set_program(prog, name)
        style = engine.groove_style if engine.groove_on else "Metronom"
        engine.start_groove(style, self.bpm)
        t = COUNT_IN_BEATS * spb
        self.notes = []
        for note, beats in song["notes"]:
            self.notes.append({"note": note, "t": t, "dur": beats * spb, "judged": None, "jt": 0.0})
            t += beats * spb
        self.end_time = t + 1.0
        self.spb = spb
        self.score, self.combo, self.max_combo = 0, 0, 0
        self.counts = {"perfect": 0, "good": 0, "miss": 0, "wrong": 0}
        self.popups = []
        self.attacks = []
        self.last_hit = -10.0
        self.combo_flash = None
        self.clock = 0.0
        self.state = "play"

    def stop(self, engine):
        """Übung abbrechen/beenden und Einstellungen wiederherstellen."""
        if self._saved is None:
            return
        s = self._saved
        engine.stop_groove()
        engine.set_scale(s["scale"])
        engine.set_key(s["key"])
        engine.set_octave(s["octave"])
        engine.set_program(s["program"], s["program_name"])     # eigenes Instrument zurück
        engine.set_groove_style(s["style"])
        engine.set_bpm(s["bpm"])
        if s["groove"]:
            engine.start_groove(s["style"], s["bpm"])
        self._saved = None

    def _finish(self, engine):
        self.stop(engine)
        total = max(len(self.notes), 1)
        hits = self.counts["perfect"] + 0.6 * self.counts["good"]
        self.accuracy = hits / total
        self.stars = 3 if self.accuracy >= 0.9 else 2 if self.accuracy >= 0.7 else 1 if self.accuracy >= 0.4 else 0
        best = self.scores.get(self._key(), {})
        self.new_best = self.score > best.get("score", -1)
        if self.new_best:
            self.scores[self._key()] = {"score": self.score, "stars": self.stars}
            save_scores(self.scores)
        self.state = "result"

    def update(self, engine, event, sounding, now):
        """Während des Spielens: Anschläge bewerten, verpasste Noten erkennen."""
        self.target_note = None
        if self.state != "play":
            return
        self.clock = engine.groove_clock()
        t = self.clock - LATENCY                 # tatsächlicher Zeitpunkt der Geste
        pending = [n for n in self.notes if n["judged"] is None]
        if event in ("on", "change") and sounding:
            due = [n for n in pending if n["t"] - EARLY_WIN <= t <= n["t"] + GOOD_WIN]
            if due and all(n["note"] != sounding for n in due):
                self.counts["wrong"] += 1        # falsches Zeichen, während eine Note fällig ist
                self.combo = 0
                self.popups.append((now, "wrong"))
            else:
                self.attacks.append({"t": t, "note": sounding, "used": False})
        # Anschläge den Noten zuordnen: jeder Anschlag zählt für genau eine Note,
        # früh anschlagen und halten ist erlaubt (wie bei Rhythmusspielen)
        for n in pending:
            if n["t"] - t > EARLY_WIN:
                break
            hit = next((a for a in self.attacks if not a["used"] and a["note"] == n["note"]
                        and n["t"] - EARLY_WIN <= a["t"] <= n["t"] + GOOD_WIN), None)
            if hit is None:
                continue
            if n["t"] > t + 0.02 and abs(n["t"] - hit["t"]) > PERFECT_WIN:
                continue                         # früher Anschlag: erst werten, wenn die Note da ist
            hit["used"] = True
            kind = "perfect" if abs(n["t"] - hit["t"]) <= PERFECT_WIN else "good"
            n["judged"], n["jt"] = kind, now
            self.combo += 1
            self.last_hit = now
            if self.combo in (5, 10, 15, 20, 30, 40, 50) or (self.combo > 50 and self.combo % 25 == 0):
                self.combo_flash = (now, self.combo)
            self.max_combo = max(self.max_combo, self.combo)
            self.score += (100 if kind == "perfect" else 50) * (1 + min(self.combo, 20) // 5)
            self.counts[kind] += 1
            self.popups.append((now, kind))
        self.attacks = [a for a in self.attacks if not a["used"] and t - a["t"] < 1.5]
        for n in self.notes:
            if n["judged"] is None and t > n["t"] + GOOD_WIN:
                n["judged"], n["jt"] = "miss", now
                self.counts["miss"] += 1
                self.combo = 0
                self.popups.append((now, "miss"))
        upcoming = [n for n in self.notes if n["judged"] is None]
        if upcoming:
            self.target_note = upcoming[0]["note"]
        if self.clock > self.end_time:
            self._finish(engine)

    def open_category(self, name):
        self.category = name
        idx = songs_in(name)
        if self.song_i not in idx:
            self.song_i = idx[0]
        self.state = "select"

    def pick(self, n):
        """Taste 1-9: n-te Kategorie bzw. n-tes Lied der Kategorie."""
        if self.state == "category" and n < len(SONG_CATEGORIES):
            self.open_category(SONG_CATEGORIES[n][0])
        elif self.state == "select":
            idx = songs_in(self.category)
            if n < len(idx):
                self.song_i = idx[n]

    def click(self, x, y):
        for r, action, value in self._regions:
            if _inside(r, x, y):
                return action, value
        return None, None

    # ------------------------------------------------------------ Zeichnen
    mouse = (-1, -1)

    def draw(self, img, glow, now, engine, hands=None, states=None, sounding=None, note=None):
        """hands: {"Left"/"Right": Hand} in Arbeitsflächen-Koordinaten, states: Finger-Zustände."""
        self._regions = []
        if self.state == "category":
            self._draw_category(img, glow)
        elif self.state == "select":
            self._draw_select(img, glow, engine)
        elif self.state == "play":
            self._draw_play(img, glow, now, hands or {}, states or {}, sounding, note)
        else:
            self._draw_result(img, glow)
        self._home_link(img, glow)

    # --- Bausteine
    def _home_link(self, img, glow):
        h, w = img.shape[:2]
        label = "← HOME"
        x1 = w - 18
        tw = int(11 * 0.9 * len(label))
        r = (x1 - tw - 10, h - 34, x1 + 4, h - 6)
        hov = _inside(r, *self.mouse)
        if not hov:
            T.rrect_alpha(img, r[:2], r[2:], 12, T.CARD, 0.5)
        ui.text_mono(img, label, (x1, h - 14), 11, T.TEXT if hov else T.TEXT_FAINT, 0.35, "right")
        if hov:
            glow.line((r[0], h - 8), (r[2], h - 8), T.CYAN, 4)
        self._regions.append((r, "back", None))

    def _button(self, img, glow, r, label, col, action, value=None, primary=False, mouse=(-1, -1)):
        hov = _inside(r, *mouse)
        h = r[3] - r[1]
        if primary or hov:
            T.rrect(img, r[:2], r[2:], h // 2, T.mix(T.CARD, col, 0.35 if primary else 0.2), -1)
            T.rrect(img, r[:2], r[2:], h // 2, col, 2)
            glow.rrect(r[:2], r[2:], h // 2, T.dim(col, 0.8), 10)
        else:
            T.rrect_alpha(img, r[:2], r[2:], h // 2, T.CARD, 0.75)
            T.rrect(img, r[:2], r[2:], h // 2, T.dim(col, 0.6), 1)
        ui.text_px(img, label, ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2 + 7), 19,
                   T.TEXT if primary or hov else T.TEXT_DIM, "sans_bold", "center")
        self._regions.append((r, action, value))

    def _chip(self, img, x, y, label, col):
        tw = int(11 * 0.9 * len(label)) + 18
        T.rrect(img, (x, y), (x + tw, y + 22), 11, T.mix(T.CARD, col, 0.08), -1)
        T.rrect(img, (x, y), (x + tw, y + 22), 11, T.dim(col, 0.6), 1)
        ui.text_mono(img, label, (x + 9, y + 15), 11, T.dim(col, 1.0), 0.35)
        return x + tw + 8

    @staticmethod
    def _fmt(n):
        return f"{n:,}"                     # englische Schreibweise: 12,480

    # --- Liedauswahl
    # --- Kategorien
    def _draw_category(self, img, glow):
        h, w = img.shape[:2]
        cx = w // 2
        ui.text_mono(img, "P R A C T I C E  M O D E", (cx, 58), 13, T.CYAN, 0.2, "center")
        T.glow_text(glow, "Choose a Category", (cx - 200, 108), 0, T.dim(T.ROSE, 0.5), family="serif", size=46)
        ui.text_px(img, "Choose a Category", (cx, 108), 46, T.TEXT, "serif", "center")
        ui.text_px(img, f"{len(SONGS)} songs and exercises in {len(SONG_CATEGORIES)} categories",
                   (cx, 138), 17, T.TEXT_DIM, "sans", "center")
        cw_, ch_, gap = 340, 150, 18
        x_start = cx - (3 * cw_ + 2 * gap) // 2
        speed = SPEEDS[self.speed_i][0]
        for k, (name, key, desc) in enumerate(SONG_CATEGORIES):
            col = T.NOTE_COLORS[key]
            x0 = x_start + (k % 3) * (cw_ + gap)
            y0 = 166 + (k // 3) * (ch_ + gap)
            r = (x0, y0, x0 + cw_, y0 + ch_)
            hov = _inside(r, *self.mouse)
            cur = name == self.category
            T.rrect(img, r[:2], r[2:], 22, T.mix(T.CARD, col, 0.2 if hov else 0.08), -1)
            T.rrect(img, r[:2], r[2:], 22, col if (hov or cur) else T.dim(col, 0.5), 2 if hov else 1)
            if hov:
                glow.rrect(r[:2], r[2:], 22, T.dim(col, 0.7), 12)
            cv2.line(img, (x0 + 26, y0 + 2), (x0 + cw_ - 26, y0 + 2), col, 3, cv2.LINE_AA)
            idx = songs_in(name)
            stars = sum(self.scores.get(f"{SONGS[i]['title']}|{speed}", {}).get("stars", 0) for i in idx)
            ui.text_mono(img, f"{len(idx)} {'SONG' if len(idx) == 1 else 'SONGS'}", (x0 + 24, y0 + 36), 10,
                         T.dim(col, 0.95), 0.3)
            size = 28
            while size > 18 and ui.width_px(name, size, "serif") > cw_ - 120:
                size -= 1                              # lange Namen verkleinern statt ins Icon laufen
            ui.text_px(img, name, (x0 + 24, y0 + 76), size, T.TEXT if hov else T.TEXT_DIM, "serif")
            dsize = 15
            while dsize > 11 and ui.width_px(desc, dsize, "sans") > cw_ - 110:
                dsize -= 1
            ui.text_px(img, desc, (x0 + 24, y0 + 104), dsize, T.TEXT_FAINT, "sans")
            star(img, (x0 + 34, y0 + 128), 9, T.AMBER, stars > 0)
            ui.text_mono(img, f"{stars} / {3 * len(idx)}", (x0 + 50, y0 + 133), 10, T.TEXT_DIM, 0.3)
            # Handzeichen der Kategorie-Farbe als Deko
            ui.draw_sign_icon(img, x0 + cw_ - 48, y0 + 62, NOTE_TO_PATTERN[key], 1.0, col,
                              T.mix(T.CARD, col, 0.2 if hov else 0.08))
            self._regions.append((r, "category", name))
        y = 166 + 2 * (ch_ + gap) + 10
        self._button(img, glow, (cx - 150, y, cx + 150, y + 46), "Back to Home", T.CORAL, "back", mouse=self.mouse)

    # --- Liedauswahl einer Kategorie
    def _draw_select(self, img, glow, engine=None):
        h, w = img.shape[:2]
        cx = w // 2
        key = CATEGORY_COLORS.get(self.category, "C")
        ccol = T.NOTE_COLORS[key]
        ui.text_mono(img, f"P R A C T I C E  M O D E   ·   {len(songs_in(self.category))} SONGS", (cx, 58), 12,
                     ccol, 0.2, "center")
        ui.text_px(img, self.category, (cx, 106), 44, T.TEXT, "serif", "center")
        # Link zurück zu den Kategorien
        r = (24, 34, 220, 64)
        hov = _inside(r, *self.mouse)
        T.rrect(img, r[:2], r[2:], 15, T.mix(T.CARD, T.CYAN, 0.15 if hov else 0.05), -1)
        T.rrect(img, r[:2], r[2:], 15, T.CYAN if hov else T.dim(T.CYAN, 0.5), 1)
        ui.text_mono(img, "← CATEGORIES", ((r[0] + r[2]) // 2, 54), 11, T.TEXT if hov else T.CYAN, 0.3, "center")
        self._regions.append((r, "categories", None))

        idx = songs_in(self.category)
        cw_, ch_, gap = 440, 56, 8
        rows = (len(idx) + 1) // 2 if len(idx) > 3 else len(idx)
        two = len(idx) > 3
        y0 = 134
        for n, i in enumerate(idx):
            song = SONGS[i]
            col_i, row_i = (n // rows, n % rows) if two else (0, n)
            x0 = (cx - cw_ - 8 if col_i == 0 else cx + 8) if two else cx - cw_ // 2
            y = y0 + row_i * (ch_ + gap)
            r = (x0, y, x0 + cw_, y + ch_)
            sel = i == self.song_i
            hov = _inside(r, *self.mouse)
            col = ccol
            if sel:
                T.rrect(img, r[:2], r[2:], 16, T.mix(T.CARD, col, 0.25), -1)
                T.rrect(img, r[:2], r[2:], 16, col, 2)
                glow.rrect(r[:2], r[2:], 16, col, 10)
            else:
                T.rrect_alpha(img, r[:2], r[2:], 16, T.CARD, 0.75)
                T.rrect(img, r[:2], r[2:], 16, col if hov else T.dim(col, 0.45), 1)
            ui.text_px(img, str(n + 1), (r[0] + 22, r[1] + 36), 22, T.dim(col, 0.95), "serif", "center")
            title = song["title"]
            size = 20
            while size > 14 and ui.width_px(title, size, "serif") > cw_ - 170:
                size -= 1
            ui.text_px(img, title, (r[0] + 44, r[1] + 28), size, T.TEXT if sel or hov else T.TEXT_DIM, "serif")
            info = f"{song['level'].upper()}  ·  {song['instrument'][0].upper()}"
            if song.get("composer"):
                info += f"  ·  {song['composer'].upper()}"
            ui.text_mono(img, info, (r[0] + 45, r[1] + 46), 9, T.dim(col, 0.85), 0.3)
            best = self.scores.get(f"{song['title']}|{SPEEDS[self.speed_i][0]}")
            for k in range(3):
                star(img, (r[2] - 80 + k * 24, r[1] + 28), 9, T.AMBER, bool(best) and best["stars"] > k)
            self._regions.append((r, "song", i))
        y = y0 + rows * (ch_ + gap) + 8
        left = cx - 300

        # Tempo
        ui.text_mono(img, "TEMPO", (left, y + 24), 11, T.TEXT_FAINT, 0.3)
        x = left + 130
        for i, (name, _) in enumerate(SPEEDS):
            self._button(img, glow, (x, y, x + 140, y + 36), name, T.BLUE, "speed", i,
                         primary=i == self.speed_i, mouse=self.mouse)
            x += 150
        # Instrument: passend zum Lied oder eigenes (Standard: eigenes, z. B. Sweep)
        y += 50
        ui.text_mono(img, "INSTRUMENT", (left, y + 24), 11, T.TEXT_FAINT, 0.3)
        song = SONGS[self.song_i]
        own = engine.program_name if engine is not None else "eigenes"
        x = left + 130
        self._button(img, glow, (x, y, x + 140, y + 36), own, T.PINK, "own_inst",
                     primary=not self.use_song_inst, mouse=self.mouse)
        self._button(img, glow, (x + 150, y, x + 290, y + 36), song["instrument"][0], T.AMBER, "song_inst",
                     primary=self.use_song_inst, mouse=self.mouse)
        self._button(img, glow, (x + 300, y, x + 440, y + 36), "Change …", T.BLUE, "settings", mouse=self.mouse)
        ui.text_mono(img, "YOURS", (x + 70, y + 50), 9, T.TEXT_FAINT, 0.3, "center")
        ui.text_mono(img, "MATCHES THE SONG", (x + 220, y + 50), 9, T.TEXT_FAINT, 0.3, "center")
        y += 66
        self._button(img, glow, (cx - 290, y, cx - 10, y + 48), "Start", T.CYAN, "start", primary=True, mouse=self.mouse)
        self._button(img, glow, (cx + 10, y, cx + 290, y + 48), "Categories", T.CORAL, "categories", mouse=self.mouse)

    # --- Spielen
    _base_cache = {}

    def base_layer(self, w, h):
        """Hintergrund + Highway (Spuren mit Farbverlauf, leuchtende Trennlinien), einmal pro Größe."""
        import numpy as np
        key = (w, h)
        if key in self._base_cache:
            return self._base_cache[key]
        img = T.background(w, h).astype(np.float32)
        geo = self._geometry(w, h)
        y_hit, y_top, _, _ = geo
        lx0, _ = ui.legend_span(w)
        order = list(T.NOTE_COLORS.keys())
        yy = np.arange(h, dtype=np.float32)[:, None]
        # vertikaler Verlauf: unten (Ziellinie) hell, nach oben ausblendend
        ramp = np.clip((yy - y_top) / max(y_hit - y_top, 1), 0, 1) ** 1.6
        for i, note in enumerate(order):
            xl, xr = lx0 + i * ui.LEGEND_CELL, lx0 + (i + 1) * ui.LEGEND_CELL
            p = [self._project(xl, 0, w, geo), self._project(xr, 0, w, geo),
                 self._project(xr, 1, w, geo), self._project(xl, 1, w, geo)]
            mask = np.zeros((h, w), np.float32)
            cv2.fillConvexPoly(mask, np.array([(int(a), int(b)) for a, b, _ in p], np.int32), 1.0, cv2.LINE_AA)
            a = (mask * (0.03 + 0.17 * ramp))[..., None]
            col = np.array(T.NOTE_COLORS[note], np.float32) * 0.55 + np.array((40, 12, 8), np.float32)
            img = img * (1 - a) + col * a
        lines = np.zeros((h, w, 3), np.float32)
        for i in range(9):                            # Trennlinien: unten hell, oben ausblendend
            xb = lx0 + i * ui.LEGEND_CELL
            xa, ya, _ = self._project(xb, 1.0, w, geo)
            cv2.line(lines, (int(xa), int(ya)), (int(xb), int(y_hit)), (255, 150, 70), 1, cv2.LINE_AA)
        lines *= (0.05 + 0.35 * ramp)[..., None]
        soft = cv2.GaussianBlur(lines, (0, 0), 3) * 1.5
        img = img + lines + soft
        out = np.clip(img, 0, 255).astype(np.uint8)
        if len(self._base_cache) > 4:
            self._base_cache.clear()
        self._base_cache[key] = out
        return out

    def _geometry(self, w, h):
        y_hit = h - ui.LEGEND_HEIGHT - 10
        y_top = 150
        k = 1.2                                     # Perspektive: oben 1/(1+k) so breit (flacher = Noten enger)
        s_min = 1 / (1 + k)
        horizon = (y_top - s_min * y_hit) / (1 - s_min)
        return y_hit, y_top, k, horizon

    def _project(self, x_bottom, z, w, geo):
        y_hit, _, k, horizon = geo
        s = 1.0 / (1.0 + k * max(z, -0.2))
        return w / 2 + (x_bottom - w / 2) * s, horizon + (y_hit - horizon) * s, s

    def _draw_play(self, img, glow, now, hands, states, sounding, held_note):
        import numpy as np
        h, w = img.shape[:2]
        geo = self._geometry(w, h)
        y_hit, y_top, _, _ = geo
        centers = ui.legend_centers(w)
        lx0, lx1 = ui.legend_span(w)
        look = 10 * self.spb                        # 10 Schläge Vorschau -> Noten liegen dicht hintereinander
        t = self.clock                              # Karten in Echtzeit (die Bewertung rechnet die Verzögerung heraus)
        target = self.target_note
        order = list(T.NOTE_COLORS.keys())

        # Highway: statische Spuren kommen als Hintergrund (base_layer), hier nur die Ziel-Spur
        for i, note in enumerate(order):
            if note != target:
                continue
            xl, xr = lx0 + i * ui.LEGEND_CELL, lx0 + (i + 1) * ui.LEGEND_CELL
            p = [self._project(xl, 0, w, geo), self._project(xr, 0, w, geo),
                 self._project(xr, 1, w, geo), self._project(xl, 1, w, geo)]
            pts = np.array([(int(a), int(b)) for a, b, _ in p], np.int32)
            col = T.NOTE_COLORS[note]
            x, y, bw, bh = cv2.boundingRect(pts)       # nur im Bereich der Spur rechnen
            roi = img[y:y + bh, x:x + bw]
            over = roi.copy()
            cv2.fillConvexPoly(over, pts - (x, y), T.mix(T.BG_TOP, col, 0.22), cv2.LINE_AA)
            cv2.addWeighted(over, 0.55, roi, 0.45, 0, roi)
            glow.poly([tuple(q) for q in pts], T.dim(col, 0.10))
        # Taktlinien quer über den Highway
        beat = int(max(t, 0) / self.spb)
        for b in range(beat, beat + 12):
            z = (b * self.spb - t) / look
            if 0 <= z <= 1:
                xa, ya, _ = self._project(lx0, z, w, geo)
                xb_, _, _ = self._project(lx1, z, w, geo)
                col = T.dim(T.TEXT_FAINT, 0.55 if b % 4 == 0 else 0.25)
                cv2.line(img, (int(xa), int(ya)), (int(xb_), int(ya)), col, 1, cv2.LINE_AA)

        # Trefferzone: so weit vor der Linie zählt ein Anschlag noch als PERFEKT
        za = PERFECT_WIN / look
        xa0, ya, _ = self._project(lx0, za, w, geo)
        xa1, _, _ = self._project(lx1, za, w, geo)
        zone = np.array([(int(xa0), int(ya)), (int(xa1), int(ya)), (lx1, int(y_hit)), (lx0, int(y_hit))], np.int32)
        x, y, bw, bh = cv2.boundingRect(zone)
        roi = img[y:y + bh, x:x + bw]
        over = roi.copy()
        cv2.fillConvexPoly(over, zone - (x, y), T.mix(T.BG_TOP, T.AMBER, 0.35), cv2.LINE_AA)
        cv2.addWeighted(over, 0.45, roi, 0.55, 0, roi)
        cv2.line(img, (int(xa0), int(ya)), (int(xa1), int(ya)), T.dim(T.AMBER, 0.45), 1, cv2.LINE_AA)
        # Ziellinie
        cv2.line(img, (lx0, int(y_hit)), (lx1, int(y_hit)), T.AMBER, 3, cv2.LINE_AA)
        glow.line((lx0, y_hit), (lx1, y_hit), T.AMBER, 14)

        # Noten (hinten zuerst)
        upcoming = [n for n in self.notes if n["judged"] is None]
        self._next_note = upcoming[0] if upcoming else None
        vis = []
        for n in self.notes:
            z = (n["t"] - t) / look
            if z > 1.05 or z < -0.25:
                continue
            vis.append((z, n))
        for z, n in sorted(vis, key=lambda v: -v[0]):
            i = order.index(n["note"])
            col = T.NOTE_COLORS[n["note"]]
            if n["judged"] in ("perfect", "good"):
                f = 1 - min((now - n["jt"]) / 0.45, 1)
                if f > 0:
                    r = int(30 + 50 * (1 - f))
                    c = (centers[i], int(y_hit))
                    cv2.ellipse(img, c, (r, int(r * 0.45)), 0, 0, 360, T.dim(col, f), 3, cv2.LINE_AA)
                    glow.circle(c, r, T.dim(col, f * 0.8), 14)
                continue
            missed = n["judged"] == "miss"
            if missed and z < 0:
                continue                           # verpasste Noten verschwinden an der Ziellinie
            z = max(z, 0.0)                        # leicht verspätete Noten bleiben an der Linie stehen
            x, y, s = self._project(centers[i], z, w, geo)
            y -= 29 * s                            # Karte landet auf der Ziellinie
            if missed:
                col = T.dim(col, 0.3)
            cw_, ch_ = int(84 * s), int(58 * s)
            p1, p2 = (int(x - cw_ / 2), int(y - ch_ / 2)), (int(x + cw_ / 2), int(y + ch_ / 2))
            fill = T.mix(T.CARD, col, 0.22)
            T.rrect(img, p1, p2, int(14 * s), fill, -1)
            T.rrect(img, p1, p2, int(14 * s), col, 2)
            if not missed:
                glow.rrect(p1, p2, int(14 * s), T.dim(col, 0.6), int(10 * s) + 2)
            ui.text_px(img, T.note_name(n["note"]), (int(x), int(y + 14 * s)), max(int(42 * s), 10),
                       T.TEXT if n is self._next_note else col, "serif", "center")

        # Bewertungen
        alive = []
        for t0, kind in self.popups:
            a = (now - t0) / 0.8
            if a >= 1:
                continue
            text, col = JUDGE_STYLE[kind]
            px = w // 2
            py = int(y_hit - 70 - 30 * a)
            tw = ui.width_px(text, 26, "serif_italic")
            T.rrect(img, (px - tw // 2 - 20, py - 26), (px + tw // 2 + 20, py + 10), 18, T.mix(T.CARD, col, 0.18), -1)
            T.rrect(img, (px - tw // 2 - 20, py - 26), (px + tw // 2 + 20, py + 10), 18, T.dim(col, 1 - a * 0.6), 1)
            ui.text_px(img, text, (px, py), 26, T.dim(col, 1 - a * 0.5), "serif_italic", "center")
            alive.append((t0, kind))
        self.popups = alive[-2:]

        # Combo-Meilenstein groß einblenden
        if self.combo_flash:
            t0, c = self.combo_flash
            a = (now - t0) / 1.2
            if a < 1:
                ccol = T.AMBER if c >= 10 else T.ROSE
                size = int(58 + 30 * min(a * 4, 1))
                y = int(h * 0.36)
                txt = f"{c}x Combo!"
                T.glow_text(glow, txt, (w // 2 - ui.width_px(txt, size, "serif_italic") // 2, y), 0,
                            T.dim(ccol, 1 - a), family="serif_italic", size=size)
                ui.text_px(img, txt, (w // 2, y), size, T.dim(ccol, 1 - 0.6 * a), "serif_italic", "center")
                ui.text_mono(img, f"P O I N T S  × {1 + min(c, 20) // 5}", (w // 2, y + 30), 12,
                             T.dim(T.TEXT, 1 - a), 0.1, "center")
            else:
                self.combo_flash = None

        # Einzählen
        if self.clock < COUNT_IN_BEATS * self.spb:
            k = COUNT_IN_BEATS - int(self.clock / self.spb)
            T.glow_text(glow, str(k), (w // 2 - 30, int(h * 0.45)), 0, T.CYAN, family="serif", size=120)
            ui.text_px(img, str(k), (w // 2, int(h * 0.45)), 120, T.TEXT, "serif", "center")
            ui.text_mono(img, "C O U N T - I N", (w // 2, int(h * 0.45) + 40), 13, T.CYAN, 0.2, "center")

        self._draw_header(img, glow, now)
        side = lx0                                  # Platz links/rechts neben dem Highway
        for which in ("Left", "Right"):
            self._draw_hand_preview(img, glow, hands.get(which), states.get(which), side, which, held_note)

    def _draw_header(self, img, glow, now):
        h, w = img.shape[:2]
        song = SONGS[self.song_i]
        # Symbol + Titel
        T.rrect(img, (24, 26), (82, 84), 18, T.mix(T.CARD, T.CYAN, 0.08), -1)
        T.rrect(img, (24, 26), (82, 84), 18, T.dim(T.CYAN, 0.7), 1)
        glow.rrect((24, 26), (82, 84), 18, T.dim(T.CYAN, 0.4), 8)
        cv2.ellipse(img, (48, 64), (8, 6), -20, 0, 360, T.CYAN, -1, cv2.LINE_AA)      # Notenkopf
        cv2.line(img, (55, 62), (55, 38), T.CYAN, 2, cv2.LINE_AA)                     # Hals
        cv2.line(img, (55, 38), (63, 46), T.CYAN, 2, cv2.LINE_AA)                     # Fähnchen
        ui.text_mono(img, "N O W  P L A Y I N G", (100, 40), 11, T.CYAN, 0.15)
        size = 34
        while size > 20 and ui.width_px(song["title"], size, "serif") > w // 2 - 170 - 100 - 20:
            size -= 2                                     # langer Titel: kleiner statt überlappen
        ui.text_px(img, song["title"], (100, 76), size, T.TEXT, "serif")
        x = 100
        labels = [song.get("genre", "").upper(), song["level"].upper(), f"{self.bpm} BPM"]
        if "instrument" in song:
            labels.append(song["instrument"][0].upper())
        for label in labels:
            x = self._chip(img, x, 90, label, T.TEXT_DIM)

        # Fortschritt
        cx = w // 2
        total = self.end_time - 1.0
        cur = min(max(self.clock - COUNT_IN_BEATS * self.spb, 0), total)
        prog = cur / max(total - COUNT_IN_BEATS * self.spb, 1e-3)
        prog = min(max(prog, 0), 1)
        fmt = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"                      # noqa: E731
        ui.text_mono(img, fmt(cur), (cx - 160, 38), 11, T.TEXT_DIM, 0.2)
        ui.text_mono(img, fmt(total - COUNT_IN_BEATS * self.spb), (cx + 160, 38), 11, T.TEXT_DIM, 0.2, "right")
        bar = int(max(self.clock - COUNT_IN_BEATS * self.spb, 0) / (4 * self.spb)) + 1
        bars = int((total - COUNT_IN_BEATS * self.spb) / (4 * self.spb) + 0.999)
        label = "C O U N T - I N" if self.clock < COUNT_IN_BEATS * self.spb else f"B A R  {min(bar, bars)} / {bars}"
        ui.text_mono(img, label, (cx, 38), 11, T.CYAN, 0.1, "center")
        T.rrect(img, (cx - 160, 48), (cx + 160, 54), 3, T.CARD, -1)
        xe = cx - 160 + max(int(320 * prog), 6)
        T.rrect(img, (cx - 160, 48), (xe, 54), 3, T.CYAN, -1)
        glow.rrect((cx - 160, 48), (xe, 54), 3, T.CYAN, 8)

        # Combo + Punkte
        best = self.scores.get(self._key(), {}).get("score", 0)
        p1, p2 = (w - 230, 22), (w - 24, 96)
        T.rrect(img, p1, p2, 20, T.mix(T.CARD, T.AMBER, 0.06), -1)
        T.rrect(img, p1, p2, 20, T.dim(T.AMBER, 0.8), 2)
        glow.rrect(p1, p2, 20, T.dim(T.AMBER, 0.5), 10)
        ui.text_px(img, self._fmt(self.score), ((p1[0] + p2[0]) // 2, 66), 38, T.AMBER, "serif", "center")
        ui.text_mono(img, f"POINTS · BEST {self._fmt(best)}", ((p1[0] + p2[0]) // 2, 86), 9, T.TEXT_DIM, 0.25, "center")
        mult = 1 + min(self.combo, 20) // 5
        c1, c2 = (w - 382, 22), (w - 242, 96)
        hot = self.combo >= 5
        pulse = max(0.0, 1.0 - (now - self.last_hit) / 0.35)     # kurzes Aufleuchten bei jedem Treffer
        ccol = T.AMBER if self.combo >= 10 else T.ROSE
        T.rrect(img, c1, c2, 20, T.mix(T.CARD, ccol, 0.08 + 0.2 * pulse + (0.08 if hot else 0)), -1)
        T.rrect(img, c1, c2, 20, ccol if self.combo >= 2 else T.dim(ccol, 0.45), 2 if self.combo >= 2 else 1)
        if self.combo >= 2:
            glow.rrect(c1, c2, 20, T.dim(ccol, 0.35 + 0.6 * pulse), 12 + int(10 * pulse))
        mid = (c1[0] + c2[0]) // 2 - 14
        size = 44 + int(8 * pulse)
        ui.text_px(img, str(self.combo), (mid, 62), size, T.TEXT if pulse > 0.5 else ccol, "serif", "center")
        ui.text_mono(img, "C O M B O", (mid, 90), 9, T.TEXT_DIM, 0.1, "center")
        # Multiplikator als kleine Plakette
        m1, m2 = (c2[0] - 40, 30), (c2[0] - 10, 52)
        T.rrect(img, m1, m2, 11, T.mix(T.CARD, ccol, 0.35 if mult > 1 else 0.08), -1)
        T.rrect(img, m1, m2, 11, T.dim(ccol, 0.9 if mult > 1 else 0.4), 1)
        ui.text_px(img, f"×{mult}", ((m1[0] + m2[0]) // 2, 47), 15, T.TEXT if mult > 1 else T.TEXT_DIM, "serif", "center")

    def _draw_hand_preview(self, img, glow, hand, state, side_w, which, held_note):
        """Große Vorschau einer Hand in einem Kreis: links die linke, rechts die rechte Hand."""
        import effects as fx
        h, w = img.shape[:2]
        r = int(min(140, side_w / 2 - 10))
        cx = side_w // 2 if which == "Left" else w - side_w // 2
        c = (cx, int(h * 0.46))
        target = self.target_note
        col = T.NOTE_COLORS.get(held_note or target, T.CYAN)   # beide Hände in derselben Farbe
        if which == "Left":
            fist = state is not None and not any(state[1:])
            if not fist:
                col = T.dim(col, 0.7)                  # offen: etwas schwächer, Faust: voll
        # Kreis
        T.rrect_alpha(img, (c[0] - r, c[1] - r), (c[0] + r, c[1] + r), r, T.mix(T.CARD, col, 0.06), 0.65)
        cv2.circle(img, c, r, T.dim(col, 0.5), 1, cv2.LINE_AA)
        cv2.circle(img, c, int(r * 0.8), T.dim(col, 0.18), 1, cv2.LINE_AA)
        glow.circle(c, r, T.dim(col, 0.25), 12)
        # Hand – größer als der Kreis darf sie ruhig sein
        if hand is not None:
            xs = [x * w for x, _ in hand.landmarks]
            ys = [y * h for _, y in hand.landmarks]
            size = max(max(xs) - min(xs), max(ys) - min(ys), 1)
            scale = (r * 1.75) / size
            mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
            mini = type(hand)(hand.side, [((c[0] + (x - mx) * scale) / w, (c[1] + (y - my) * scale) / h)
                                          for x, y in zip(xs, ys)], hand.world)
            fx.draw_hand(img, glow, mini, col, state, 0.0, 3)
        else:
            ui.text_px(img, "Show hand", (c[0], c[1] + 8), 20, T.TEXT_FAINT, "sans", "center")
        # Beschriftung
        if which == "Left":
            title = "L E F T  H A N D"
            if hand is None:
                info = "NOT IN VIEW"
            else:
                info = "FIST  ·  PLAYING" if not any(state[1:]) else "OPEN  ·  READY"
        else:
            title = "R I G H T  H A N D"
            if hand is None:
                info = "NOT IN VIEW"
            elif held_note:
                info = f"SHOWS {T.note_name(held_note)}" + ("  ·  CORRECT" if held_note == target else "")
            else:
                info = "NO SIGN"
        ui.text_mono(img, title, (c[0], c[1] - r - 16), 11, T.dim(col, 0.9), 0.1, "center")
        dot = T.GREEN if hand is not None else T.CORAL
        cv2.circle(img, (c[0], c[1] + r + 20), 3, dot, -1, cv2.LINE_AA)
        ui.text_mono(img, info, (c[0], c[1] + r + 42), 10, T.TEXT_DIM, 0.2, "center")
        if which == "Right" and target:
            ui.text_px(img, f"next note: {T.note_name(target)}", (c[0], c[1] + r + 66), 17, T.NOTE_COLORS[target], "sans_bold", "center")

    # --- Ergebnis
    def _draw_result(self, img, glow):
        h, w = img.shape[:2]
        bw, bh = 600, 480
        ox, oy = (w - bw) // 2, (h - bh) // 2
        T.rrect(img, (ox, oy), (ox + bw, oy + bh), 26, (46, 8, 10), -1)
        T.rrect(img, (ox, oy), (ox + bw, oy + bh), 26, T.dim(T.AMBER, 0.7), 2)
        glow.rrect((ox, oy), (ox + bw, oy + bh), 26, T.dim(T.AMBER, 0.5), 10)
        cx = w // 2
        ui.text_mono(img, "R E S U L T", (cx, oy + 40), 11, T.AMBER, 0.1, "center")
        ui.text_px(img, SONGS[self.song_i]["title"], (cx, oy + 82), 34, T.TEXT, "serif", "center")
        for k in range(3):
            star(img, (cx - 70 + k * 70, oy + 136), 28, T.AMBER, self.stars > k, glow)
        ui.text_px(img, f"{self._fmt(self.score)}", (cx, oy + 222), 56, T.AMBER, "serif", "center")
        ui.text_mono(img, "P O I N T S" + ("   ·   N E W  B E S T" if self.new_best else ""),
                     (cx, oy + 246), 10, T.TEXT_DIM if not self.new_best else T.AMBER, 0.1, "center")
        rows = [("PERFECT", self.counts["perfect"], T.CYAN), ("GOOD", self.counts["good"], T.GREEN),
                ("MISSED", self.counts["miss"], T.CORAL), ("WRONG", self.counts["wrong"], T.PINK)]
        for k, (name, val, col) in enumerate(rows):
            x = ox + 75 + k * 150
            ui.text_px(img, str(val), (x, oy + 298), 30, col, "serif", "center")
            ui.text_mono(img, name, (x, oy + 318), 10, T.TEXT_DIM, 0.2, "center")
        info = f"Accuracy {int(self.accuracy * 100)} %   ·   best combo {self.max_combo}"
        ui.text_px(img, info, (cx, oy + 352), 16, T.TEXT_DIM, "sans", "center")
        by = oy + 378
        self._button(img, glow, (ox + 30, by, ox + 290, by + 44), "Play Again", T.CYAN, "again", primary=True, mouse=self.mouse)
        self._button(img, glow, (ox + 310, by, ox + 570, by + 44), "Song List", T.BLUE, "select", mouse=self.mouse)
