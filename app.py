from pathlib import Path
import os
from functools import lru_cache
from uuid import uuid4

from flask import Flask, jsonify, render_template, request

from src.rice_classifier.config import CLASS_NAMES, MODEL_PATHS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
PREDICTION_HISTORY = []


def available_model():
    return next((path for path in MODEL_PATHS if path.exists()), None)


@lru_cache(maxsize=1)
def load_model(model_path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


@app.get("/")
def index():
    return render_template("index.html", classes=CLASS_NAMES, model=available_model(), history=PREDICTION_HISTORY[-10:][::-1])


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": available_model() is not None})


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    model_path = available_model()
    if not uploaded or not uploaded.filename:
        return render_template("index.html", classes=CLASS_NAMES, model=model_path, error="Please choose an image first.")
    if not model_path:
        return render_template("index.html", classes=CLASS_NAMES, model=None, error="The UI is ready, but the trained model has not been added to the models folder yet.")
    try:
        from src.rice_classifier.inference import predict_image
        image_path = UPLOAD_DIR / f"{uuid4().hex}{Path(uploaded.filename).suffix.lower() or '.jpg'}"
        uploaded.save(image_path)
        label, confidence = predict_image(load_model(str(model_path)), image_path)
        image_path.unlink(missing_ok=True)
        PREDICTION_HISTORY.append({"label": label, "confidence": round(confidence * 100, 1)})
        warning = "This image may not be a rice grain. Try a clear rice image." if confidence < 0.65 else None
        return render_template("index.html", classes=CLASS_NAMES, model=model_path, result=label, confidence=confidence * 100, warning=warning, history=PREDICTION_HISTORY[-10:][::-1])
    except Exception as exc:
        return render_template("index.html", classes=CLASS_NAMES, model=model_path, error=f"Prediction failed: {exc}")


@app.post("/api/predict")
def api_predict():
    uploaded = request.files.get("image")
    model_path = available_model()
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Send an image using the 'image' field."}), 400
    if not model_path:
        return jsonify({"error": "Model not found."}), 503
    try:
        from src.rice_classifier.inference import predict_image
        image_path = UPLOAD_DIR / f"{uuid4().hex}.jpg"
        uploaded.save(image_path)
        label, confidence = predict_image(load_model(str(model_path)), image_path)
        image_path.unlink(missing_ok=True)
        response = {"label": label, "confidence": round(confidence, 4)}
        if confidence < 0.65:
            response["warning"] = "Low confidence. The image may not be a rice grain."
        return jsonify(response)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
