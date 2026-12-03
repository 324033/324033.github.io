"""
MediaPipe Two-Hand Gesture Recognizer (Aufgabe 2.4)

Erkennt Handgesten beider Hände in Echtzeit über die Webcam und zeigt
- die erkannte Geste pro Hand (mit Konfidenz),
- farbcodierte Landmarks/Skelett pro Hand (Links = Cyan, Rechts = Orange).

Steuerung: [Q] oder [ESC] beendet das Programm.
"""

import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

WINDOW = "MediaPipe Two-Hand Gesture Studio"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gesture_recognizer.task")

# Farben (BGR) pro Hand
HAND_COLORS = {
    "Left": (230, 200, 0),    # Cyan
    "Right": (0, 140, 255),   # Orange
}
BG = (25, 25, 32)
YELLOW = (0, 210, 255)
WHITE = (255, 255, 255)

# Verbindungen der 21 Hand-Landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Daumen
    (0, 5), (5, 6), (6, 7), (7, 8),          # Zeigefinger
    (5, 9), (9, 10), (10, 11), (11, 12),     # Mittelfinger
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ringfinger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # kleiner Finger
]
FINGERTIPS = {4, 8, 12, 16, 20}

GESTURE_NAMES = {
    "None": "-",
    "Closed_Fist": "Fist",
    "Open_Palm": "Open Palm",
    "Pointing_Up": "Pointing Up",
    "Thumb_Down": "Thumb Down",
    "Thumb_Up": "Thumb Up",
    "Victory": "Victory",
    "ILoveYou": "ILoveYou",
}


# ---------------------------------------------------------------- Ladebildschirm
def loading_screen(title, status, progress, hint):
    img = np.full((540, 960, 3), BG, np.uint8)
    cv2.putText(img, title, (250, 220), cv2.FONT_HERSHEY_DUPLEX, 1.3, WHITE, 2, cv2.LINE_AA)
    cv2.putText(img, status, (260, 285), cv2.FONT_HERSHEY_DUPLEX, 0.9, YELLOW, 2, cv2.LINE_AA)
    x0, y0, w, h = 260, 315, 440, 18
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (60, 70, 85), -1)
    cv2.rectangle(img, (x0, y0), (x0 + int(w * max(0.0, min(progress, 1.0))), y0 + h), YELLOW, -1)
    cv2.putText(img, hint, (260, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, img)
    return cv2.waitKey(30) & 0xFF


def download_model():
    """Lädt das Modell herunter (falls nötig) und zeigt dabei einen Fortschrittsbalken."""
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return True
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    state = {"progress": 0.0, "done": False, "error": None}

    def hook(blocks, block_size, total):
        if total > 0:
            state["progress"] = blocks * block_size / total

    def worker():
        tmp = MODEL_PATH + ".part"
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp, hook)
            os.replace(tmp, MODEL_PATH)
        except Exception as e:  # noqa: BLE001
            state["error"] = e
        state["done"] = True

    threading.Thread(target=worker, daemon=True).start()
    while not state["done"]:
        key = loading_screen("MediaPipe Gesture Studio", "Downloading model...",
                             state["progress"], "First start only - please wait...")
        if key in (ord("q"), 27):
            return False
    if state["error"]:
        print("Model download failed:", state["error"])
        return False
    return True


# ---------------------------------------------------------------- Zeichnen
def draw_label(img, text, org, color, scale=0.6):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + base - 2), (40, 30, 30), -1)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + base - 2), color, 1)
    cv2.putText(img, text, (x + 6, y - 4), cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)


def draw_corners(img, x1, y1, x2, y2, color, length=20, t=3):
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, t, cv2.LINE_AA)


def draw_hand(img, landmarks, color, label):
    h, w = img.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 3, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if i in FINGERTIPS:
            cv2.circle(img, p, 9, WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, p, 9, color, 3, cv2.LINE_AA)
        else:
            cv2.circle(img, p, 5, color, -1, cv2.LINE_AA)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 20
    x1, y1 = max(min(xs) - pad, 0), max(min(ys) - pad, 0)
    x2, y2 = min(max(xs) + pad, w - 1), min(max(ys) + pad, h - 1)
    draw_corners(img, x1, y1, x2, y2, color)
    draw_label(img, label, (x1, max(y1 - 8, 30)), color)


def draw_header(img, entries, fps):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 50), (40, 30, 30), -1)
    x = 15
    if not entries:
        cv2.putText(img, "Show your hands to the camera", (x, 33),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (180, 180, 180), 1, cv2.LINE_AA)
    for text, color in entries:
        cv2.putText(img, text, (x, 33), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 1, cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)[0][0] + 40
    fps_txt = f"{fps:4.1f} FPS"
    cv2.putText(img, fps_txt, (w - 120, 33), cv2.FONT_HERSHEY_DUPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "[Q]/[ESC] exit", (w - 150, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- Hauptprogramm
def main():
    print("=" * 50)
    print(" MediaPipe Two-Hand Gesture Recognizer")
    print(" Supports up to 2 hands in real time.")
    print(" Recognized: Fist, Open Palm, Pointing, Victory, etc.")
    print(" Controls: Press [Q] or [ESC] to exit")
    print("=" * 50)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 540)

    if not download_model():
        cv2.destroyAllWindows()
        return

    loading_screen("MediaPipe Gesture Studio", "Loading model...", 0.5,
                   "Loading local vision model on CPU, please wait...")
    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    recognizer = vision.GestureRecognizer.create_from_options(options)

    loading_screen("MediaPipe Gesture Studio", "Connecting to camera...", 0.8,
                   "Waiting for webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        recognizer.close()
        cv2.destroyAllWindows()
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    start = time.monotonic()
    last_ts = -1
    fps, prev = 0.0, time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARNING: Could not read frame from camera.")
                break
            # Spiegeln -> Selfie-Ansicht; dann stimmt "Left/Right" mit der echten Hand überein
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int((time.monotonic() - start) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            result = recognizer.recognize_for_video(mp_image, ts)

            entries = []
            for i, landmarks in enumerate(result.hand_landmarks):
                side = result.handedness[i][0].category_name if result.handedness else "Left"
                # MediaPipe liefert die Seiten für das gespiegelte Bild vertauscht
                side = {"Left": "Right", "Right": "Left"}.get(side, side)
                color = HAND_COLORS.get(side, WHITE)
                if result.gestures and result.gestures[i]:
                    g = result.gestures[i][0]
                    name, score = GESTURE_NAMES.get(g.category_name, g.category_name), g.score
                else:
                    name, score = "-", 0.0
                label = f"{side}: {name} ({score * 100:.0f}%)"
                draw_hand(frame, landmarks, color, label)
                entries.append((f"{side.upper()}: {name} ({score * 100:.0f}%)", color))
            entries.sort(key=lambda e: e[0])  # LEFT vor RIGHT

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now
            draw_header(frame, entries, fps)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        recognizer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Starting MediaPipe Two-Hand Gesture Recognizer...")
    print("Controls: Press 'q' or 'ESC' to exit.")
    main()
