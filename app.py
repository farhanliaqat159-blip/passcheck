"""Passcheck API: serves the password-strength model and the frontend.

Privacy by design: the API accepts character *counts*, never the password.
Run:  python app.py        (dev)   |   gunicorn app:app   (production)
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).parent
MAX_LEN = 128  # matches the frontend input limit

model = joblib.load(BASE / "model" / "model.pkl")
FEATURES = list(model.feature_names_in_)  # uppercase, lowercase, digits, special_characters, length
LABELS = {0: "weak", 1: "medium", 2: "strong"}
assert list(model.classes_) == [0, 1, 2], "Unexpected classes in model"

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 2048  # payloads are tiny; reject anything larger


def parse_features(payload):
    """Return (row, error). Validates types, ranges and internal consistency."""
    feats = (payload or {}).get("features")
    if not isinstance(feats, dict):
        return None, "Send a JSON body like {\"features\": {...}}."
    missing = [f for f in FEATURES if f not in feats]
    if missing:
        return None, f"Missing feature(s): {', '.join(missing)}."
    row = {}
    for name in FEATURES:
        v = feats[name]
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= MAX_LEN:
            return None, f"'{name}' must be a whole number from 0 to {MAX_LEN}."
        row[name] = v
    parts = row["uppercase"] + row["lowercase"] + row["digits"] + row["special_characters"]
    if parts != row["length"]:
        return None, "Character counts must add up to length."
    return row, None


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/api/model")
def model_info():
    imp = {n: round(float(i), 3) for n, i in zip(FEATURES, model.feature_importances_)}
    return jsonify(type=type(model).__name__, trees=int(model.n_estimators),
                   features=FEATURES, importances=imp, labels=LABELS)


@app.post("/api/predict")
def predict():
    row, err = parse_features(request.get_json(silent=True))
    if err:
        return jsonify(error=err), 400
    X = pd.DataFrame([row])[FEATURES]
    proba = model.predict_proba(X)[0]
    cls = int(model.classes_[int(np.argmax(proba))])
    return jsonify(
        label=LABELS[cls],
        level=cls,
        score=round(float(100 * (0.5 * proba[1] + proba[2]))),  # 0-100 for the meter
        confidence=round(float(proba.max()), 3),
        probabilities={LABELS[int(c)]: round(float(p), 3) for c, p in zip(model.classes_, proba)},
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Request too large."), 413


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Not found."), 404


@app.after_request
def secure(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; script-src 'self' 'unsafe-inline'; connect-src 'self'"
    )
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
