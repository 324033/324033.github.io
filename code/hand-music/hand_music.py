"""
Hand Music – mit den Händen Musik spielen

    Rechte Hand: Fingerzeichen wählt die Note (C D E F G A H C')
    Linke Hand:  Faust schließen = Ton spielen, Faust halten = Ton halten,
                 Hand öffnen = Ton stoppen

Instrument-Menü (per Hand): linke Hand Zeige- + kleiner Finger 1 s halten (oder Taste M)
Einstellungen (Maus):       Zahnrad oben rechts, Taste TAB oder E

Übungsmodus:                Startbildschirm -> Übungsmodus (Lieder lernen, Punkte, Sterne)

Tasten:  1-9 = Instrument der Kategorie,  TAB/E = Einstellungen,  M = Handmenü,  G = Begleitung,
         S = SoundFont,  R = Hall,  B = Hintergrund,  H = Anleitung,  D = Debug,  F = Vollbild,
         ESC = zurück zum Startbildschirm,  Q = beenden

Das Fenster ist frei skalierbar (auch Vollbild): die Arbeitsfläche passt sich dem
Seitenverhältnis an, Bedienelemente behalten ihre Größe und werden zentriert.
"""

import math
import time

import cv2

import effects as fx
import theme as T
import ui
from finger_signs import FingerReader, Stabilizer, is_fist, note_for
from finger_test import draw_debug
from downloads import download_soundfonts
from hand_tracking import CameraStream, HandTracker, TrackingThread, download_model
from instrument_menu import InstrumentMenu
from instruments import CATEGORIES, DEFAULT
from music import SCALE_LABELS
from settings import SettingsPanel, gear_icon
from start import GuideOverlay, StartScreen
from practice import PracticeMode
from sound_engine import SoundEngine
from trigger import NoteTrigger

WINDOW = "Hand Music"
DISPLAY_SIZE = (1280, 720)  # Startgröße des Fensters
TRAIL_H = 64


def draw_status(img, glow, st, settings):
    """Kopfzeile im freien Spiel: Note, Instrument, Chips, Begleitung, Zahnrad."""
    w = img.shape[1]
    sounding, note = st["sounding"], st["note"]
    shown = sounding or note
    col = T.NOTE_COLORS.get(shown, T.CYAN)
    cat = CATEGORIES[st["cat"]]
    name = cat["items"][st["inst"]][0]

    # --- Notenfeld (zeigt die gewählte / klingende Note)
    p1, p2 = (24, 26), (82, 84)
    if sounding:
        T.rrect(img, p1, p2, 18, T.mix(T.CARD, col, 0.35), -1)
        T.rrect(img, p1, p2, 18, col, 2)
        glow.rrect(p1, p2, 18, col, 14)
    else:
        T.rrect(img, p1, p2, 18, T.mix(T.CARD, col, 0.08), -1)
        T.rrect(img, p1, p2, 18, T.dim(col, 0.7 if shown else 0.4), 1)
    if shown:
        lab = st.get("label") or shown
        ui.text_px(img, lab, (53, 68), 30 if len(lab) <= 2 else 22, T.TEXT if sounding else col, "serif", "center")
    else:
        cv2.ellipse(img, (48, 64), (8, 6), -20, 0, 360, T.dim(T.CYAN, 0.7), -1, cv2.LINE_AA)
        cv2.line(img, (55, 62), (55, 38), T.dim(T.CYAN, 0.7), 2, cv2.LINE_AA)
        cv2.line(img, (55, 38), (63, 46), T.dim(T.CYAN, 0.7), 2, cv2.LINE_AA)

    # --- Titel: Instrument
    if sounding:
        mode = "P L A Y I N G"
    elif not st["right_seen"]:
        mode = "S H O W  R I G H T  H A N D"
    elif note:
        mode = "R E A D Y  -  M A K E  A  L E F T  F I S T"
    else:
        mode = "F R E E  P L A Y"
    ui.text_mono(img, mode, (100, 40), 11, col if sounding else T.CYAN, 0.15)
    ui.text_px(img, name, (100, 76), 34, T.TEXT, "serif")

    # --- Chips: Kategorie, Tonleiter, Auslöser
    def chip(x, label, c, on=False):
        tw = int(11 * 0.9 * len(label)) + 18
        T.rrect(img, (x, 90), (x + tw, 112), 11, T.mix(T.CARD, c, 0.3 if on else 0.08), -1)
        T.rrect(img, (x, 90), (x + tw, 112), 11, c if on else T.dim(c, 0.6), 1)
        if on:
            glow.rrect((x, 90), (x + tw, 112), 11, T.dim(c, 0.7), 6)
        ui.text_mono(img, label, (x + 9, 105), 11, T.TEXT if on else c, 0.35)
        return x + tw + 8

    x = chip(100, cat["name"].upper(), cat["color"])
    x = chip(x, st["scale_txt"].upper(), T.AMBER)
    left = st["left_state"]
    lcol = T.NOTE_COLORS.get(shown, T.PINK)
    ltxt = {"fist": "TRIGGER: FIST", "open": "TRIGGER: OPEN", None: "SHOW LEFT HAND"}[left]
    chip(x, ltxt, lcol if left else T.TEXT_FAINT, on=left == "fist")

    # --- Begleitung (Karte rechts)
    gc_x = w - 24 - 58
    p1, p2 = (gc_x - 196, 22), (gc_x - 10, 96)
    on = st["groove_on"]
    gcol = T.PINK
    T.rrect(img, p1, p2, 20, T.mix(T.CARD, gcol, 0.08 if on else 0.03), -1)
    T.rrect(img, p1, p2, 20, T.dim(gcol, 0.8 if on else 0.35), 2 if on else 1)
    if on:
        glow.rrect(p1, p2, 20, T.dim(gcol, 0.45), 10)
    mid = (p1[0] + p2[0]) // 2
    ui.text_px(img, st["groove_style"] if on else "Backing", (mid, 60), 28 if on else 22,
               gcol if on else T.TEXT_DIM, "serif", "center")
    sub = f"{st['bpm']} BPM  ·  G = OFF" if on else "G = ON"
    ui.text_mono(img, sub, (mid, 86), 9, T.TEXT_DIM, 0.25, "center")
    if on and st["beat"] >= 0:
        for k in range(4):
            b_on = st["beat"] % 4 == k
            cv2.circle(img, (p1[0] + 18, 38 + k * 12), 4 if b_on else 2, gcol if b_on else T.TEXT_FAINT, -1, cv2.LINE_AA)

    # --- Zahnrad
    gc = (w - 24 - 29, 59)
    settings.gear_rect = (gc[0] - 29, 22, gc[0] + 29, 96)
    hov = settings.gear_rect[0] <= settings.mouse[0] <= settings.gear_rect[2] and \
        settings.gear_rect[1] <= settings.mouse[1] <= settings.gear_rect[3]
    T.rrect(img, settings.gear_rect[:2], settings.gear_rect[2:], 20, T.mix(T.CARD, T.BLUE, 0.1 if hov else 0.04), -1)
    T.rrect(img, settings.gear_rect[:2], settings.gear_rect[2:], 20, T.BLUE if hov else T.dim(T.BLUE, 0.6), 2 if hov else 1)
    gear_icon(img, gc, 14, T.BLUE if hov else T.dim(T.BLUE, 0.85), 2)
    if hov:
        glow.rrect(settings.gear_rect[:2], settings.gear_rect[2:], 20, T.BLUE, 10)
    ui.text_mono(img, f"{st['fps']:.0f} FPS  ·  {st['font'].upper()}", (w - 24, 116), 9, T.TEXT_FAINT, 0.25, "right")


def home_link(img, glow, mouse_pos):
    """Link unten rechts: zurück zur Startseite. Gibt das Klick-Rechteck zurück."""
    h, w = img.shape[:2]
    label = "← HOME"
    x1 = w - 18
    tw = int(11 * 0.9 * len(label))
    r = (x1 - tw - 10, h - 34, x1 + 4, h - 6)
    hov = r[0] <= mouse_pos[0] <= r[2] and r[1] <= mouse_pos[1] <= r[3]
    ui.text_mono(img, label, (x1, h - 14), 11, T.TEXT if hov else T.TEXT_FAINT, 0.35, "right")
    if hov:
        glow.line((r[0], h - 8), (r[2], h - 8), T.CYAN, 4)
    return r


def window_canvas_size():
    """Größe der Arbeitsfläche passend zum aktuellen Fenster."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        ww, wh = DISPLAY_SIZE
    return T.canvas_size(ww, wh)


class Mouse:
    """Merkt sich Mausposition und Klicks für Startbildschirm und Anleitung."""

    def __init__(self, settings):
        self.settings = settings
        self.pos = (-1, -1)
        self.clicks = []
        self.scale = (1.0, 1.0)     # Fenster-Pixel -> Arbeitsflächen-Pixel

    def __call__(self, event, x, y, flags, param):
        x, y = int(x * self.scale[0]), int(y * self.scale[1])
        self.settings.on_mouse(event, x, y, flags, param)
        self.pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((x, y))

    def pop(self):
        c, self.clicks = self.clicks, []
        return c


def main():
    print("=" * 60)
    print(" Hand Music")
    print(" Right hand: note  |  Left fist: play")
    print(" Settings: gear (top right) / TAB / E   |   How to play: H")
    print(" Hand menu: hold left index + pinky for 1s or [M]")
    print(" [1-9] Instrument  [G] Backing track  [S] SoundFont  [R] Reverb  [B] Background  [F] Fullscreen")
    print(" [ESC] Back  [Q] Quit")
    print("=" * 60)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *DISPLAY_SIZE)
    # Beim ersten Start: SoundFonts herunterladen (nicht im Git-Repository, da zu groß)
    def sf_progress(name, optional):
        hint = "First start only - ESC skips this optional SoundFont" if optional else "First start only - please wait..."
        return lambda p: ui.loading_screen(WINDOW, f"Downloading {name}...", p, hint) not in (27,)
    download_soundfonts(sf_progress)
    ui.loading_screen(WINDOW, "Loading instruments...", 0.2, "Loading SoundFont, please wait...")
    try:
        engine = SoundEngine()
    except RuntimeError as e:
        print("ERROR:", e)
        cv2.destroyAllWindows()
        return
    print(" Sound:", engine.device_name)

    ok = download_model(lambda p: ui.loading_screen(WINDOW, "Downloading model...", p,
                                                    "First start only - please wait...") not in (ord("q"), 27))
    if not ok:
        engine.close()
        cv2.destroyAllWindows()
        return
    ui.loading_screen(WINDOW, "Loading model...", 0.5, "Loading local vision model on CPU, please wait...")
    tracker = HandTracker()
    ui.loading_screen(WINDOW, "Preparing graphics...", 0.7, "Rendering hand signs, please wait...")
    ui.prewarm(*window_canvas_size(), subs=ui.SOLFEGE)    # Icons + Tasten-Karten vorab rendern
    ui.loading_screen(WINDOW, "Connecting to camera...", 0.8, "Waiting for webcam...")
    cam = CameraStream().start()
    if not cam.ok:
        print("ERROR: Could not open webcam.")
        tracker.close()
        engine.close()
        return

    # --- Instrument-Auswahl
    sel = {"cat": None, "inst": 0}

    def select(cat_i, inst_i):
        cat = CATEGORIES[cat_i]
        inst_i = max(0, min(inst_i, len(cat["items"]) - 1))
        if cat_i != sel["cat"]:
            engine.set_octave(cat["octave"])
        name, prog = cat["items"][inst_i]
        engine.set_program(prog, name)
        sel["cat"], sel["inst"] = cat_i, inst_i

    select(*DEFAULT)

    readers = {"Left": FingerReader(), "Right": FingerReader()}
    # Wenig Entprellung = schnelle Reaktion (die Hysterese in FingerReader verhindert Flackern)
    note_stab = Stabilizer(frames=2)
    fist_stab = Stabilizer(frames=1)
    trigger = NoteTrigger(engine)
    menu = InstrumentMenu()
    settings = SettingsPanel()
    guide = GuideOverlay()
    start = StartScreen()
    practice = PracticeMode()
    mouse = Mouse(settings)
    cv2.setMouseCallback(WINDOW, mouse)
    scene = "start"                     # "start", "play" oder "practice"
    block_trigger = False
    show_debug = False
    opts = {"trails": True, "visuals": True}
    stage = fx.Stage("linien")
    size = None
    glow = None
    particles, ripples, trail = fx.Particles(), fx.Ripples(), fx.NoteTrail()
    trails, visuals = fx.FingerTrails(), fx.MusicVisuals()
    fps, prev = 0.0, time.monotonic()
    misses = 0
    home_r = None
    worker = TrackingThread(cam, tracker).start()   # Erkennung läuft parallel zum Zeichnen

    def leave_practice():
        nonlocal scene
        if practice.is_playing:
            practice.stop(engine)
        practice.state = "category"
        scene = "start"
        start.reset()

    try:
        while True:
            res = worker.get()
            if res is None:
                misses += 1
                if worker.error or misses > 5:
                    print("WARNING: No camera frames / tracking error:", worker.error)
                    break
                continue
            misses = 0
            cam_frame, hand_list, _ = res
            now = time.monotonic()

            # --- Arbeitsfläche passend zum Fenster (responsive)
            new_size = window_canvas_size()
            if new_size != size:
                size = new_size
                glow = T.Glow(*size)
            cw, ch = size
            vp = T.viewport(cw, ch)
            hand_list = [T.remap_hand(h, vp, cw, ch) for h in hand_list]
            hands = {h.side: h for h in hand_list}
            if scene == "practice" and practice.is_playing:
                frame = practice.base_layer(cw, ch).copy()   # Hintergrund + Highway (vorberechnet)
            else:
                frame = stage.compose(cam_frame, hand_list, size, vp)

            for side, reader in readers.items():
                if side in hands:
                    reader.update(hands[side].world)
                else:
                    reader.reset()

            right, left = hands.get("Right"), hands.get("Left")
            note = note_stab.update(note_for(readers["Right"].states) if right else None)
            left_state = fist_stab.update(("fist" if is_fist(readers["Left"].states) else "open") if left else None)
            left_fist = left_state == "fist"
            overlay_open = settings.is_open or guide.is_open
            practicing = scene == "practice" and practice.is_playing

            # --- Maus: Einstellungen
            if scene != "play" and not settings.is_open:
                settings.gear_rect = (0, 0, 0, 0)
            for action, value in settings.pop_actions():
                if action == "open":
                    settings.toggle(sel["cat"])
                    menu.is_open = False
                elif action == "close":
                    settings.is_open = False
                elif action == "instrument":
                    select(*value)
                elif action == "font":
                    engine.set_soundfont(value)
                elif action == "reverb":
                    engine.toggle_reverb()
                elif action == "octave":
                    engine.set_octave(engine.octave + value)
                elif action == "stage":
                    stage.mode = value
                elif action == "scale":
                    engine.set_scale(value)
                elif action == "key":
                    engine.set_key(engine.key + value)
                elif action == "groove" and engine.supports_groove:
                    engine.toggle_groove()
                elif action == "style":
                    engine.set_groove_style(value)
                elif action == "bpm":
                    engine.set_bpm(engine.bpm + 5 * value)
                elif action == "gvol":
                    engine.set_groove_volume(engine.groove_volume + 0.1 * value)
                elif action in ("trails", "visuals"):
                    opts[action] = not opts[action]

            # --- Maus: Startbildschirm, Anleitung, Übungsmodus
            clicks = mouse.pop()
            practice.mouse = mouse.pos
            if guide.is_open and clicks:
                guide.is_open = False
            elif not overlay_open and scene == "start":
                for x, y in clicks:
                    action = start.click(x, y)
                    if action == "play":
                        scene = "play"
                        block_trigger = True
                    elif action == "practice":
                        scene = "practice"
                        practice.state = "category"
                    elif action == "guide":
                        guide.is_open = True
                    elif action == "settings":
                        settings.toggle(sel["cat"])
                    elif action == "quit":
                        raise KeyboardInterrupt
            elif not overlay_open and scene == "play":
                for x, y in clicks:
                    if home_r and home_r[0] <= x <= home_r[2] and home_r[1] <= y <= home_r[3]:
                        scene = "start"
                        menu.is_open = False
                        trigger.update(None, False, now)
                        start.reset()
            elif not overlay_open and scene == "practice":
                for x, y in clicks:
                    action, value = practice.click(x, y)
                    if action == "song":
                        practice.song_i = value
                    elif action == "speed":
                        practice.speed_i = value
                    elif action in ("start", "again"):
                        practice.start(engine, now)
                        block_trigger = True
                    elif action == "select":
                        practice.state = "select"
                    elif action == "category":
                        practice.open_category(value)
                    elif action == "categories":
                        practice.state = "category"
                    elif action == "song_inst":
                        practice.use_song_inst = True
                    elif action == "own_inst":
                        practice.use_song_inst = False
                    elif action == "settings":            # eigenes Instrument in den Einstellungen ändern
                        practice.use_song_inst = False
                        settings.tab = "instrumente"
                        settings.toggle(sel["cat"])
                    elif action == "back":
                        leave_practice()

            # --- Startbildschirm per Hand: linke Faust halten
            if scene == "start" and not overlay_open and start.update(now, left_fist):
                scene = "play"
                block_trigger = True

            # --- Spiel-Logik
            cat = CATEGORIES[sel["cat"]]
            event = None
            can_play = (scene == "play" or practicing)
            if can_play:
                was_open = menu.is_open
                chosen = None
                if scene == "play" and not overlay_open:
                    chosen = menu.update(now, readers["Left"].states, left is not None, right, left_fist,
                                         len(cat["items"]), size)
                if chosen is not None:
                    select(sel["cat"], chosen)
                if menu.is_open or was_open or overlay_open:
                    # Nach dem Schließen muss die linke Hand erst wieder öffnen,
                    # sonst würde die Auswahl-Faust sofort einen Ton spielen.
                    block_trigger = True
                if not left_fist:
                    block_trigger = False
                if menu.is_open or overlay_open or block_trigger:
                    event = trigger.update(None, False, now)
                else:
                    event = trigger.update(note, left_fist, now)
            else:
                trigger.update(None, False, now)
            sounding = trigger.sounding
            if scene == "practice":
                practice.update(engine, event, sounding, now)
            trail.update(sounding, now)

            # --- Effekte beim Anschlagen
            if event in ("on", "change") and sounding and scene == "practice":
                lane = ui.legend_centers(cw)[fx.NOTE_ORDER.index(sounding)]
                particles.burst((lane, ch - ui.LEGEND_HEIGHT - 10), fx.note_color(sounding))
            elif event in ("on", "change") and sounding:
                col = fx.note_color(sounding)
                if right:
                    tip = right.landmarks[8]
                    particles.burst((int(tip[0] * cw), int(tip[1] * ch)), col)
                if left and event == "on":
                    ripples.add(fx.hand_center(left, cw, ch), col, now)

            # --- Zeichnen: Hintergrund-Visuals, Lichtspuren, Hände
            dt = now - prev
            fps = 0.9 * fps + 0.1 / max(dt, 1e-6)
            prev = now
            shown = (sounding or note) if can_play else None
            hand_col = fx.note_color(shown) if shown else None
            accent = hand_col or cat["color"]
            if opts["visuals"]:
                visuals.draw_background(frame, glow, engine, accent, now)
            vis = 1.0 if can_play else 0.45           # Menüs: Hände gedämpft im Hintergrund
            rcol = T.dim(hand_col or fx.NEON_RIGHT, vis)
            base = T.dim(hand_col or fx.NEON_LEFT, vis)
            lcol = base if left_fist else T.dim(base, 0.7)
            big_hands = scene != "practice"          # im Übungsmodus: Hände in der Vorschau links
            if opts["trails"] and big_hands:
                if right:
                    for f, tip_i in enumerate(fx.TIPS):
                        if readers["Right"].states[f]:
                            x, y = right.landmarks[tip_i]
                            trails.add(("R", f), (x * cw, y * ch), rcol, now)
                if left and left_fist:
                    trails.add(("L", 0), fx.hand_center(left, cw, ch), lcol, now)
                trails.draw(frame, glow, now)
            ripples.draw(frame, now, glow)
            if right and big_hands:
                pulse = 0.5 + 0.5 * math.sin(now * 12) if sounding else 0.0
                if opts["visuals"] and sounding:
                    visuals.set_wave(engine.wave)
                    visuals.draw_wave_ring(frame, glow, fx.hand_center(right, cw, ch), rcol)
                fx.draw_hand(frame, glow, right, rcol, readers["Right"].states, pulse)
                if note and can_play:
                    x1, y1, x2, _ = ui.hand_box(frame, right)
                    lab = engine.note_label(note)
                    ui.text_px(frame, lab, ((x1 + x2) // 2, max(y1 - 8, 160)), 40, rcol, "serif", "center")
            if left and big_hands:
                fx.draw_hand(frame, glow, left, lcol, readers["Left"].states, 0.0)
            particles.update_draw(frame, min(dt, 0.2), glow)
            if show_debug:
                if right:
                    draw_debug(frame, right, readers["Right"], ui.RIGHT_COLOR)
                if left:
                    draw_debug(frame, left, readers["Left"], ui.LEFT_COLOR)

            labels = engine.labels()
            subs = ui.SOLFEGE if engine.scale == "Dur" else ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]
            home_r = None
            if scene == "play":
                legend_top = ch - ui.LEGEND_HEIGHT
                lx0, lx1 = ui.legend_span(cw)
                trail.draw(frame, now, (lx0 + 6, legend_top - TRAIL_H - 4, lx1 - 6, legend_top - 8), glow)
                ui.draw_legend(frame, sounding or note, playing=sounding is not None, labels=labels, subs=subs)
                draw_status(frame, glow, {
                    "sounding": sounding, "note": note, "right_seen": right is not None,
                    "left_state": left_state, "now": now, "cat": sel["cat"], "inst": sel["inst"],
                    "octave": engine.octave, "font": engine.sound_name, "reverb": engine.reverb_on,
                    "fps": fps, "label": engine.note_label(sounding or note),
                    "scale_txt": f"{engine.note_label('C').rstrip(chr(39))} {SCALE_LABELS[engine.scale]}",
                    "groove_on": engine.groove_on, "groove_style": engine.groove_style, "bpm": engine.bpm,
                    "beat": engine.backend.beat_index if engine.groove_on else -1,
                }, settings)
                menu.draw_hold(frame, glow, left, now)
                home_r = home_link(frame, glow, mouse.pos)
            elif scene == "practice":
                if practice.is_playing:
                    ui.draw_legend(frame, sounding, playing=sounding is not None, subs=ui.SOLFEGE,
                                   labels=tuple(T.note_name(n) for n in fx.NOTE_ORDER),
                                   mark=practice.target_note)
                practice.draw(frame, glow, now, engine, hands,
                              {k: r.states for k, r in readers.items()}, sounding, note)
            else:
                start.draw(frame, glow, now, mouse.pos, left)
            glow.apply(frame)

            # --- Überlagerungen
            if scene == "play" and menu.is_open:
                menu.draw(frame, glow, cat, sel["inst"])
                glow.apply(frame)
            if settings.is_open:
                settings.draw(frame, glow, {
                    "cat": sel["cat"], "inst": sel["inst"], "fonts": engine.soundfont_names,
                    "font": engine.soundfont_index, "reverb": engine.reverb_on,
                    "octave": engine.octave, "stage": stage.mode,
                    "scale": engine.scale, "key_name": engine.note_label("C").rstrip("'"),
                    "labels": labels, "groove": engine.groove_on, "groove_ok": engine.supports_groove,
                    "style": engine.groove_style, "bpm": engine.bpm, "gvol": engine.groove_volume,
                    "trails": opts["trails"], "visuals": opts["visuals"],
                })
                glow.apply(frame)
            if guide.is_open:
                guide.draw(frame, glow)
                glow.apply(frame)

            mouse.scale = ui.present(WINDOW, frame)     # weich auf Fenstergröße skalieren
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == 27:                       # ESC: Fenster schließen -> eine Ebene zurück -> Ende
                if settings.is_open or menu.is_open or guide.is_open:
                    settings.is_open = menu.is_open = guide.is_open = False
                elif scene == "play":
                    scene = "start"
                    trigger.update(None, False, now)
                    start.reset()
                elif scene == "practice":
                    if practice.is_playing:
                        practice.stop(engine)
                        practice.state = "select"
                    elif practice.state in ("result",):
                        practice.state = "select"
                    elif practice.state == "select":
                        practice.state = "category"
                    else:
                        leave_practice()
                else:
                    break
            if key in (13, 32) and not overlay_open:     # Enter / Leertaste
                if scene == "start":
                    scene = "play"
                elif scene == "practice" and practice.state in ("select", "result"):
                    practice.start(engine, now)
                    block_trigger = True
            if ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if scene == "practice" and practice.state in ("category", "select"):
                    practice.pick(idx)
                elif idx < len(CATEGORIES[sel["cat"]]["items"]):
                    select(sel["cat"], idx)
            if key in (9, ord("e"), ord("E")) and not practicing:   # TAB / E
                settings.toggle(sel["cat"])
                menu.is_open = False
            if key in (ord("h"), ord("H")):
                guide.toggle()
            if key in (ord("d"), ord("D")):
                show_debug = not show_debug
            if key in (ord("m"), ord("M")) and scene == "play" and not overlay_open:
                menu.toggle()
            if key in (ord("g"), ord("G")) and not practicing and engine.supports_groove:
                engine.toggle_groove()
            if key in (ord("b"), ord("B")):
                stage.next_mode()
            if key in (ord("f"), ord("F"), 122):          # F (oder F11): Vollbild an/aus
                full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
            if key in (ord("s"), ord("S")):
                if not engine.next_soundfont():
                    print("The other SoundFont is not loaded yet.")
            if key in (ord("r"), ord("R")):
                engine.toggle_reverb()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        trigger.release()
        worker.stop()
        cam.stop()
        time.sleep(0.15)   # Erkennungs-Thread beenden lassen, bevor das Modell geschlossen wird
        tracker.close()
        engine.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
