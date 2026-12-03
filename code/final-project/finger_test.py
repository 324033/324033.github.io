"""
Fingerzeichen-Test (Meilenstein 3) – Hand Music

Zeigt live, welche Finger erkannt werden und welche Note die rechte Hand anzeigt.
Die linke Hand wird als "Faust" oder "offen" angezeigt (später der Auslöser).
Es wird noch kein Ton gespielt.

Tasten:  D = Debug-Werte (Winkel) ein/aus,  Q / ESC = beenden
"""

import time

import cv2

import ui
from finger_signs import FINGER_NAMES, FingerReader, Stabilizer, is_fist, note_for, pattern_of
from hand_tracking import CameraStream, HandTracker, download_model

WINDOW = "Hand Music - Finger Sign Test"


def draw_debug(img, hand, reader, color):
    x1, y1, x2, y2 = ui.hand_box(img, hand)
    x, y = min(x2 + 10, img.shape[1] - 190), max(y1, 60)
    ui.panel(img, x, y, x + 180, y + 5 * 24 + 10, alpha=0.8)
    for f in range(5):
        on = reader.states[f]
        val = reader.debug.get(f, 0.0)
        # Daumen: Abstand im Verhältnis zur Handgröße, andere Finger: Beugewinkel in Grad
        s = f"{FINGER_NAMES[f]:<7}{val:6.2f}" if f == 0 else f"{FINGER_NAMES[f]:<7}{val:6.0f}"
        ui.text(img, s, (x + 8, y + 24 + f * 24), 0.55, ui.GREEN if on else ui.GRAY, 1, ui.FONT_S)
        cv2.circle(img, (x + 165, y + 18 + f * 24), 6, ui.GREEN if on else ui.DARK, -1, cv2.LINE_AA)


def draw_top_bar(img, note, right_seen, left_state, fps):
    w = img.shape[1]
    ui.panel(img, 0, 0, w, 70, alpha=0.85)
    # Rechte Hand -> Note
    if not right_seen:
        r_txt, r_col = "Right hand: not in view", ui.GRAY
    elif note is None:
        r_txt, r_col = "Right hand: no sign", ui.GRAY
    else:
        r_txt, r_col = "Right hand: note", ui.RIGHT_COLOR
    ui.text(img, r_txt, (20, 43), 0.75, r_col)
    if note:
        tw, _ = ui.text_size(r_txt, 0.75)
        ui.text(img, note, (20 + tw + 15, 52), 1.6, ui.YELLOW, 3)
    # Linke Hand -> Faust / offen
    l_txt = {"fist": "Left hand: FIST", "open": "Left hand: open", None: "Left hand: not in view"}[left_state]
    l_col = ui.LEFT_COLOR if left_state else ui.GRAY
    tw, _ = ui.text_size(l_txt, 0.75)
    ui.text(img, l_txt, (w // 2 + 60, 43), 0.75, l_col)
    if left_state == "fist":
        cv2.circle(img, (w // 2 + 60 + tw + 25, 36), 12, ui.LEFT_COLOR, -1, cv2.LINE_AA)
    ui.text(img, f"{fps:4.1f} FPS", (w - 110, 43), 0.55, ui.WHITE, 1, ui.FONT_S)


def main():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)

    ok = download_model(lambda p: ui.loading_screen(WINDOW, "Downloading model...", p,
                                                    "First start only - please wait...") not in (ord("q"), 27))
    if not ok:
        cv2.destroyAllWindows()
        return
    ui.loading_screen(WINDOW, "Loading model...", 0.5, "Loading local vision model on CPU, please wait...")
    tracker = HandTracker()
    ui.loading_screen(WINDOW, "Connecting to camera...", 0.8, "Waiting for webcam...")
    cam = CameraStream().start()
    if not cam.ok:
        print("ERROR: Could not open webcam.")
        tracker.close()
        return

    readers = {"Left": FingerReader(), "Right": FingerReader()}
    note_stab = Stabilizer(frames=2)
    fist_stab = Stabilizer(frames=1)
    show_debug = False
    fps, prev = 0.0, time.monotonic()
    frame_id, misses = None, 0

    try:
        while True:
            frame_id, frame = cam.read(frame_id)
            if frame is None:
                misses += 1
                if misses > 5:
                    print("WARNING: Could not read frame from camera.")
                    break
                continue
            misses = 0
            hands = {h.side: h for h in tracker.process(frame)}
            frame = cv2.resize(frame, (1280, 960))

            for side, reader in readers.items():
                if side in hands:
                    reader.update(hands[side].world)
                else:
                    reader.reset()

            right, left = hands.get("Right"), hands.get("Left")
            note = note_stab.update(note_for(readers["Right"].states) if right else None)
            left_state = fist_stab.update(("fist" if is_fist(readers["Left"].states) else "open") if left else None)

            if right:
                pat = "".join(str(v) for v in pattern_of(readers["Right"].states))
                ui.draw_hand(frame, right, ui.RIGHT_COLOR, readers["Right"].states,
                             f"Right: {note or '-'}  [{pat}]")
                if show_debug:
                    draw_debug(frame, right, readers["Right"], ui.RIGHT_COLOR)
            if left:
                ui.draw_hand(frame, left, ui.LEFT_COLOR, readers["Left"].states,
                             "Left: FIST" if left_state == "fist" else "Left: open")
                if show_debug:
                    draw_debug(frame, left, readers["Left"], ui.LEFT_COLOR)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            draw_top_bar(frame, note, right is not None, left_state, fps)
            ui.draw_legend(frame, note)
            ui.text(frame, "[D] Debug  [Q] Quit", (frame.shape[1] - 210, 95), 0.5, ui.GRAY, 1, ui.FONT_S)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("d"), ord("D")):
                show_debug = not show_debug
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
