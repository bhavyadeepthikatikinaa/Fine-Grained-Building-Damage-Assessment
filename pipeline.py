"""Glue: detection + damage grid + uncertainty -> one JSON-friendly result dict."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from . import damage
from .detector import get_detector, peek_status

WORK_SIDE = 960
UNC_FLAG = 0.60   # tiles at or above this uncertainty are flagged for a human look
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def warm_up() -> None:
    """Load the detector in the background so the first upload is not slow."""
    threading.Thread(target=get_detector, daemon=True).start()


def backend_status() -> dict:
    return peek_status()


def _fit(bgr: np.ndarray, side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = side / max(h, w)
    if scale >= 1.0:
        return bgr
    return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _grid(a: np.ndarray, digits: int = 3) -> list:
    return np.round(a.astype(np.float64), digits).tolist()


def _overall_label(mean_damage: float, built_tiles: int) -> str:
    if built_tiles == 0:
        return "No built area found"
    if mean_damage < 0.15:
        return "Largely intact"
    if mean_damage < 0.30:
        return "Light damage"
    if mean_damage < 0.50:
        return "Moderate damage"
    if mean_damage < 0.70:
        return "Severe damage"
    return "Catastrophic damage"


def analyze_image(bgr: np.ndarray) -> dict:
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    work = _fit(bgr, WORK_SIDE)
    wh, ww = work.shape[:2]
    prepare_ms = (time.perf_counter() - t0) * 1000

    # ---- people & objects -------------------------------------------------------------
    detector = get_detector()
    t = time.perf_counter()
    detections = detector.detect(work)
    detect_ms = (time.perf_counter() - t) * 1000

    # ---- damage + uncertainty ---------------------------------------------------------
    dmg = damage.assess(work)
    rows, cols = dmg["rows"], dmg["cols"]
    cls, score, unc, built = dmg["cls"], dmg["score"], dmg["unc"], dmg["built"]

    t = time.perf_counter()
    # ---- join detections to the tile they stand in ------------------------------------
    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d["box"]
        c = min(cols - 1, int(((x1 + x2) / 2) * cols))
        r = min(rows - 1, int(((y1 + y2) / 2) * rows))
        d["id"] = i
        d["tile"] = [r, c]
        d["tile_class"] = int(cls[r, c])
        d["at_risk"] = bool(d["kind"] == "human" and built[r, c] and cls[r, c] >= 2)

    n_built = int(built.sum())
    counts = [int(((cls == k) & built).sum()) for k in range(len(damage.CLASS_NAMES))]
    pct = [round(100.0 * n / n_built, 1) if n_built else 0.0 for n in counts]
    mean_damage = float(score[built].mean()) if n_built else 0.0
    mean_unc = float(unc[built].mean()) if n_built else 0.0

    order = np.argsort(-(unc * built).ravel())[:6]
    review = [
        {"r": int(i // cols), "c": int(i % cols), "unc": round(float(unc.ravel()[i]), 3), "cls": int(cls.ravel()[i])}
        for i in order
        if built.ravel()[i]
    ]

    people = [d for d in detections if d["kind"] == "human"]
    summary = {
        "overall_label": _overall_label(mean_damage, n_built),
        "mean_damage": round(mean_damage, 3),
        "mean_uncertainty": round(mean_unc, 3),
        "class_names": damage.CLASS_NAMES,
        "class_counts": counts,
        "class_pct": pct,
        "built_tiles": n_built,
        "total_tiles": int(rows * cols),
        "people": len(people),
        "people_at_risk": sum(1 for d in people if d["at_risk"]),
        "objects": len(detections) - len(people),
        "vehicles_in_damage": sum(1 for d in detections if d["label"] in VEHICLES and d["tile_class"] >= 2),
        "unc_threshold": UNC_FLAG,
        "uncertain_tiles": int(((unc >= UNC_FLAG) & built).sum()),
        "review": review,
    }
    fuse_ms = (time.perf_counter() - t) * 1000

    tm = dmg["timings"]
    n_people, n_objects = summary["people"], summary["objects"]
    steps = [
        {
            "key": "prepare",
            "title": "Prepare the image",
            "detail": f"Decoded {w}×{h}px and normalised it to {ww}×{wh}px for analysis.",
            "ms": round(prepare_ms),
        },
        {
            "key": "detect",
            "title": "Find people & objects",
            "detail": f"{detector.backend} found {n_people} people and {n_objects} other objects.",
            "ms": round(detect_ms),
        },
        {
            "key": "features",
            "title": "Read tile features",
            "detail": f"{rows}×{cols} tiles, six cues each: {', '.join(damage.FEATURE_NAMES)}.",
            "ms": round(tm["features"]),
        },
        {
            "key": "damage",
            "title": "Score damage",
            "detail": "Weighted cues → sigmoid severity; k-means + neighbour smoothing steady the map.",
            "ms": round(tm["fuse"]),
        },
        {
            "key": "uncertainty",
            "title": "Measure uncertainty",
            "detail": f"{damage.MC_RUNS} Monte-Carlo augmentations → per-tile spread and class entropy.",
            "ms": round(tm["mc"]),
        },
        {
            "key": "report",
            "title": "Compile the report",
            "detail": f"{n_built} built tiles graded, {summary['uncertain_tiles']} flagged for human review.",
            "ms": round(fuse_ms),
        },
    ]

    return {
        "meta": {
            "backend": detector.backend,
            "width": w,
            "height": h,
            "work_width": ww,
            "work_height": wh,
            "mc_runs": damage.MC_RUNS,
            "total_ms": round((time.perf_counter() - t0) * 1000),
        },
        "grid": {"rows": rows, "cols": cols},
        "tiles": {
            "score": _grid(score),
            "sigma": _grid(dmg["sigma"]),
            "unc": _grid(unc),
            "cls": cls.astype(int).tolist(),
            "built": built.astype(int).tolist(),
            "driver": dmg["driver"].astype(int).tolist(),
        },
        "feature_names": damage.FEATURE_NAMES,
        "detections": detections,
        "summary": summary,
        "steps": steps,
    }
