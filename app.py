"""Hearthlight – fine-grained building damage & uncertainty atlas.

Run this file in PyCharm (green ▶ next to `if __name__ == "__main__"`), then open
http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

import db
from ml.pipeline import analyze_image, backend_status, warm_up

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
STORED_MAX_SIDE = 1600  # images are stored (and shown) at most this large

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB upload limit
db.init_db()


# ----------------------------------------------------------------------------- helpers
def _public(row, full: bool = False) -> dict:
    data = {
        "id": row["id"],
        "title": row["title"],
        "original_name": row["original_name"],
        "image_url": f"/uploads/{row['stored_name']}",
        "created_at": row["created_at"],
        "width": row["width"],
        "height": row["height"],
        "severity_label": row["severity_label"],
        "mean_damage": row["mean_damage"],
        "mean_uncertainty": row["mean_uncertainty"],
        "people": row["people"],
        "objects": row["objects"],
        "labels": [x for x in (row["labels"] or "").split(",") if x],
        "backend": row["backend"],
    }
    if full:
        data["result"] = json.loads(row["result_json"])
    return data


def _limit_side(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- pages
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/uploads/<path:name>")
def uploads(name: str):
    return send_from_directory(UPLOAD_DIR, name)


# ----------------------------------------------------------------------------- API
@app.get("/api/status")
def api_status():
    return jsonify({**backend_status(), "stored": db.count_analyses()})


@app.post("/api/analyze")
def api_analyze():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="No image was received."), 400

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="That file could not be read as an image."), 400
    img = _limit_side(img, STORED_MAX_SIDE)

    try:
        result = analyze_image(img)
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("analysis failed")
        return jsonify(error=f"Analysis failed: {exc}"), 500

    stored_name = f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(UPLOAD_DIR / stored_name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    title = Path(file.filename).stem[:80] or "Untitled scene"
    new_id = db.insert_analysis(
        title=title,
        original_name=file.filename,
        stored_name=stored_name,
        width=img.shape[1],
        height=img.shape[0],
        result=result,
    )
    return jsonify(_public(db.get_analysis(new_id), full=True))


@app.get("/api/history")
def api_history():
    query = request.args.get("q", "").strip()
    sort = request.args.get("sort", "newest")
    limit = min(int(request.args.get("limit", 60)), 200)
    rows = db.search_analyses(query, sort, limit)
    return jsonify(items=[_public(r) for r in rows], total=db.count_analyses(), query=query)


@app.get("/api/analysis/<int:analysis_id>")
def api_analysis(analysis_id: int):
    row = db.get_analysis(analysis_id)
    if row is None:
        abort(404)
    return jsonify(_public(row, full=True))


@app.delete("/api/analysis/<int:analysis_id>")
def api_delete(analysis_id: int):
    stored_name = db.delete_analysis(analysis_id)
    if stored_name is None:
        abort(404)
    try:
        (UPLOAD_DIR / stored_name).unlink(missing_ok=True)
    except OSError:
        pass
    return jsonify(ok=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That image is larger than 30 MB."), 413


if __name__ == "__main__":
    warm_up()  # load the detector in the background while the server starts
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
