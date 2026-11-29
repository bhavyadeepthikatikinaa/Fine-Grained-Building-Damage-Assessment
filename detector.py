"""People & object detection.

Primary  : Ultralytics YOLOv8 (deep learning, COCO-pretrained – finds "person", "car", "truck" ...).
Fallback : OpenCV's built-in HOG + linear-SVM pedestrian detector (people only, no download needed).

The first YOLO run downloads the small `yolov8n.pt` weights (~6 MB) once. If that fails
(offline, no torch, ...) the app keeps working with the HOG fallback and tells you in the header.
Set HEARTHLIGHT_WEIGHTS=yolov8s.pt (or a path to your own fine-tuned weights) to change the model.
"""
from __future__ import annotations

import math
import os
import threading

import cv2
import numpy as np

MAX_DETECTIONS = 60


class Detector:
    def __init__(self) -> None:
        self.backend = "OpenCV HOG (people only)"
        self.ready = False
        self._yolo = None
        self._hog = None
        self._lock = threading.Lock()
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        weights = os.environ.get("HEARTHLIGHT_WEIGHTS", "yolov8n.pt")
        try:
            from ultralytics import YOLO  # imported lazily so the app still starts without it

            self._yolo = YOLO(weights)
            self.backend = f"YOLOv8 · {os.path.basename(weights)}"
        except Exception as exc:  # noqa: BLE001 - any failure -> fallback
            print(f"[detector] YOLO unavailable ({type(exc).__name__}: {exc}). Using OpenCV HOG fallback.")
            self._use_hog()
        self.ready = True

    def _use_hog(self) -> None:
        self._yolo = None
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.backend = "OpenCV HOG (people only)"

    # ---------------------------------------------------------------- detection
    def detect(self, bgr: np.ndarray) -> list[dict]:
        with self._lock:
            if self._yolo is not None:
                try:
                    return self._detect_yolo(bgr)
                except Exception as exc:  # noqa: BLE001
                    print(f"[detector] YOLO failed at runtime ({exc}); switching to HOG.")
                    self._use_hog()
            return self._detect_hog(bgr)

    def _detect_yolo(self, bgr: np.ndarray) -> list[dict]:
        h, w = bgr.shape[:2]
        result = self._yolo.predict(bgr, imgsz=960, conf=0.20, iou=0.5, verbose=False)[0]
        names = result.names
        found = []
        for box in result.boxes:
            label = str(names[int(box.cls[0])])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            found.append(_make(label, float(box.conf[0]), x1 / w, y1 / h, x2 / w, y2 / h))
        return _finish(found)

    def _detect_hog(self, bgr: np.ndarray) -> list[dict]:
        h, w = bgr.shape[:2]
        rects, weights = self._hog.detectMultiScale(bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
        found = []
        for (x, y, bw, bh), score in zip(rects, np.asarray(weights).ravel()):
            if score < 0.35:
                continue
            conf = 1.0 / (1.0 + math.exp(-float(score)))
            found.append(_make("person", conf, x / w, y / h, (x + bw) / w, (y + bh) / h))
        return _finish(found)


def _make(label: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> dict:
    clip = lambda v: round(min(1.0, max(0.0, v)), 4)  # noqa: E731
    return {
        "label": label,
        "kind": "human" if label == "person" else "object",
        "conf": round(conf, 3),
        "box": [clip(x1), clip(y1), clip(x2), clip(y2)],
    }


def _finish(found: list[dict]) -> list[dict]:
    found.sort(key=lambda d: d["conf"], reverse=True)
    return found[:MAX_DETECTIONS]


# ---------------------------------------------------------------- singleton helpers
_detector: Detector | None = None
_guard = threading.Lock()


def get_detector() -> Detector:
    global _detector
    with _guard:
        if _detector is None:
            _detector = Detector()
        return _detector


def peek_status() -> dict:
    """Non-blocking status for the UI header."""
    if _detector is None:
        return {"ready": False, "backend": "Loading detector…"}
    return {"ready": _detector.ready, "backend": _detector.backend}
