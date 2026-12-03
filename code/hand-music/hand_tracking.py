"""
Hand-Tracking für Hand Music: Webcam + MediaPipe Hand Landmarker.

    cam = CameraStream().start()         # liest die Kamera in einem eigenen Thread
    tracker = HandTracker()
    frame = cam.read()                   # immer das neueste Bild (schon gespiegelt)
    hands = tracker.process(frame)       # Liste von Hand-Objekten

Performance: Die Kamera läuft parallel zur Erkennung, damit das Warten auf ein
neues Kamerabild nicht zur Rechenzeit dazukommt.
"""

import os
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")

# MediaPipe liefert für das gespiegelte Webcam-Bild die Seiten vertauscht
# (am echten Rechner getestet). True = "Left"/"Right" umdrehen.
SWAP_HANDEDNESS = True
_SWAP = {"Left": "Right", "Right": "Left"}


@dataclass
class Hand:
    side: str            # "Left" oder "Right" (aus Sicht der Person, Bild ist gespiegelt)
    landmarks: list      # 21 x (x, y) normalisiert 0..1 im Bild
    world: list          # 21 x (x, y, z) in Metern, unabhängig vom Bildformat
    gesture: str = "None"
    gesture_score: float = 0.0


def download_model(progress_cb=None):
    """Lädt das Handmodell, falls es fehlt (siehe downloads.download_file)."""
    from downloads import download_file
    return download_file(MODEL_URL, MODEL_PATH, progress_cb)


# ------------------------------------------------------------------ Kamera
def open_camera(index=0, width=640, height=480):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    # MJPG: viele Webcams liefern sonst bei DirectShow nur 5-10 Bilder/s
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraStream:
    """Liest die Kamera in einem Hintergrund-Thread und hält nur das neueste Bild."""

    def __init__(self, index=0, width=640, height=480, mirror=True):
        self.cap = open_camera(index, width, height)
        self.mirror = mirror
        self._frame = None
        self._id = 0
        self._cond = threading.Condition()
        self._running = False
        self.fps = 0.0

    @property
    def ok(self):
        return self.cap is not None

    def start(self):
        if self.cap is None:
            return self
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def _loop(self):
        prev = time.monotonic()
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            with self._cond:
                self._frame = frame
                self._id += 1
                self._cond.notify_all()

    def read(self, last_id=None, timeout=1.0):
        """Gibt (bild_id, bild) zurück. Mit last_id wird auf ein neueres Bild gewartet."""
        with self._cond:
            if last_id is not None:
                self._cond.wait_for(lambda: self._id != last_id or not self._running, timeout)
            elif self._frame is None:
                self._cond.wait_for(lambda: self._frame is not None or not self._running, timeout)
            if self._frame is None:
                return self._id, None
            frame, fid = self._frame, self._id
        return fid, (cv2.flip(frame, 1) if self.mirror else frame.copy())

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self.cap is not None:
            self.cap.release()


# ------------------------------------------------------------------ Tracker
class HandTracker:
    def __init__(self, num_hands=2, min_confidence=0.5):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._det = vision.HandLandmarker.create_from_options(options)
        self._start = time.monotonic()
        self._last_ts = -1
        self.ms = 0.0   # Rechenzeit pro Bild (geglättet)

    def process(self, frame_bgr):
        """Erwartet ein bereits gespiegeltes BGR-Bild und gibt die erkannten Hände zurück."""
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.monotonic() - self._start) * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self._det.detect_for_video(image, ts)

        hands = []
        for i, lms in enumerate(res.hand_landmarks):
            side = res.handedness[i][0].category_name if res.handedness and res.handedness[i] else "Right"
            if SWAP_HANDEDNESS:
                side = _SWAP.get(side, side)
            world = res.hand_world_landmarks[i] if res.hand_world_landmarks else lms
            hands.append(Hand(
                side=side,
                landmarks=[(p.x, p.y) for p in lms],
                world=[(p.x, p.y, p.z) for p in world],
            ))

        # Manchmal werden beide Hände als dieselbe Seite erkannt. Dann nach Position
        # zuordnen: Im gespiegelten Bild ist die linke Hand links.
        if len(hands) == 2 and hands[0].side == hands[1].side:
            hands.sort(key=lambda h: h.landmarks[0][0])
            hands[0].side, hands[1].side = "Left", "Right"

        self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t0) * 1000
        return hands

    def close(self):
        self._det.close()


class TrackingThread:
    """Führt Kamera-Lesen und Handerkennung in einem eigenen Thread aus.

    So läuft die Erkennung des nächsten Bildes, während das Hauptprogramm
    das vorige Bild zeichnet (nutzt mehrere Prozessorkerne).
    """

    def __init__(self, cam, tracker):
        self.cam, self.tracker = cam, tracker
        self._result = None          # (frame, hands, zeitpunkt)
        self._cond = threading.Condition()
        self._running = False
        self.error = None

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def _loop(self):
        frame_id = None
        while self._running:
            frame_id, frame = self.cam.read(frame_id)
            if frame is None:
                continue
            try:
                hands = self.tracker.process(frame)
            except Exception as e:  # noqa: BLE001
                self.error = e
                break
            with self._cond:
                self._result = (frame, hands, time.monotonic())
                self._cond.notify_all()
        self._running = False
        with self._cond:
            self._cond.notify_all()

    def get(self, timeout=1.0):
        """Wartet auf das nächste Ergebnis: (frame, hands, zeitpunkt) oder None."""
        with self._cond:
            self._cond.wait_for(lambda: self._result is not None or not self._running, timeout)
            res, self._result = self._result, None
        return res

    def stop(self):
        self._running = False
