"""Local web app for detecting free and occupied parking spaces."""

import base64
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request

from detector import ParkingDetector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
MODEL_DIR = Path(__file__).resolve().parent / "model"


@lru_cache(maxsize=1)
def load_model():
    weights = MODEL_DIR / "detector.onnx"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    return ParkingDetector(weights)


def show_result(image, model):
    height, width = image.shape[:2]
    if max(width, height) > 1600:
        scale = 1600 / max(width, height)
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    detections = model.predict(image)
    height, width = image.shape[:2]
    markers = []
    for (x1, y1, x2, y2), occupied in detections:
        markers.append({
            "x": round(50 * (x1 + x2) / width, 3),
            "y": round(50 * (y1 + y2) / height, 3),
            "occupied": occupied,
        })
    _, jpeg = cv2.imencode(".jpg", image)
    occupied = sum(status for _, status in detections)
    return {
        "image": base64.b64encode(jpeg.tobytes()).decode("ascii"),
        "markers": markers,
        "free": len(detections) - occupied,
        "occupied": occupied,
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/")
def analyze():
    upload = request.files.get("photo")
    data = upload.read() if upload else b""
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        image = None
    if image is None:
        return render_template("index.html", error="Не удалось открыть фото. Выберите JPG или PNG."), 400

    try:
        model = load_model()
    except FileNotFoundError:
        return render_template("index.html", error="Файл модели detector.onnx отсутствует."), 503

    return render_template("index.html", result=show_result(image, model))


@app.errorhandler(413)
def too_large(_error):
    return render_template("index.html", error="Выберите файл меньше 10 МБ."), 413


if __name__ == "__main__":
    app.run(port=5000)
