"""
PlantGuard AI — Standalone Flask Web Application
Provides a beginner-friendly Python web server for uploading leaf images,
running real MobileNetV2 inference via predict.py, and returning structured
disease classifications, confidence percentages, and evaluation metrics.
"""

import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from predict import EVAL_PATH, ImageValidationError, LeafClassifier

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "model" / "training_history.json"
KNOWLEDGE_PATH = BASE_DIR / "disease_knowledge.json"

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB max upload

# Load the trained Keras model once at startup for fast reuse
classifier = LeafClassifier()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "classes": classifier.class_names})


@app.route("/api/model-info", methods=["GET"])
def model_info():
    evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8")) if EVAL_PATH.exists() else {}
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8")) if HISTORY_PATH.exists() else {}
    knowledge = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8")) if KNOWLEDGE_PATH.exists() else {}
    return jsonify(
        {
            "evaluation": evaluation,
            "training_history": history,
            "supported_classes": knowledge,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No image file provided under form key 'file'."}), 400

    uploaded = request.files["file"]
    if not uploaded or uploaded.filename == "":
        return jsonify({"error": "No image file selected."}), 400

    filename = uploaded.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in {".jpg", ".jpeg", ".png"}:
        return (
            jsonify(
                {
                    "error": f"Unsupported file extension '{ext}'. Please upload a JPG, JPEG, or PNG image."
                }
            ),
            400,
        )

    try:
        image_bytes = uploaded.read()
        result = classifier.predict_bytes(image_bytes)
        result["filename"] = filename
        return jsonify(result), 200
    except ImageValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, debug=False)
