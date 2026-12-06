"""Flask REST API for the sentiment model — basic deployment example.

Run:
    pip install flask joblib
    python src/train.py            # one-time training
    python app.py                  # serves on http://127.0.0.1:5000

Endpoints:
    GET  /              -> API info (this page)
    GET  /health        -> {"status": "ok"}
    POST /predict       {"text": "..."}          -> {"label": ..., "confidence": ...}
    POST /predict/batch {"texts": ["...", ...]}  -> {"results": [...]}
"""

import sys
from pathlib import Path

# The saved pipeline imports preprocessing helpers from src/.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from flask import Flask, jsonify, render_template, request
import joblib

MODEL_PATH = Path(__file__).parent / "models" / "sentiment_model.joblib"

app = Flask(__name__)

# Load once at startup; for production use a WSGI server (gunicorn/waitress)
# behind a process manager (systemd, Docker, etc.).
_model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def _classify(text):
    if _model is None:
        return None, None, "Model not trained yet — run `python src/train.py` first."
    if not isinstance(text, str) or not text.strip():
        return None, None, "Field 'text' must be a non-empty string."
    label = _model.predict([text])[0]
    conf = None
    try:
        conf = float(_model.predict_proba([text]).max())
    except Exception:
        pass
    return label, conf, None


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api")
def api_info():
    return jsonify({
        "service": "sentiment-analysis",
        "endpoints": {
            "GET  /": "web UI",
            "GET  /health": "health check",
            "POST /predict": '{"text": "..."} -> {"label", "confidence"}',
            "POST /predict/batch": '{"texts": ["..."]} -> {"results"}',
        },
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": _model is not None})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    label, conf, err = _classify(text)
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"label": label, "confidence": conf})


@app.post("/predict/batch")
def predict_batch():
    data = request.get_json(silent=True) or {}
    texts = data.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        return jsonify({"error": "Field 'texts' must be a non-empty list of strings."}), 400
    results = []
    for t in texts:
        label, conf, err = _classify(t)
        results.append({"text": t, "label": label, "confidence": conf, "error": err})
    return jsonify({"results": results})


if __name__ == "__main__":
    # debug=False is important for any real deployment.
    app.run(host="127.0.0.1", port=5000, debug=False)
