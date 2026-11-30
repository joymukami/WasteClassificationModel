"""
Local server for the Waste Classifier web page.
Folder structure expected:
  WASTE CLASSIFICATION MODEL/
  ├── model/
  │     ├── efficientnet_b0_waste_10class.keras
  │     └── classes_10class.json
  ├── static/
  │     └── style.css
  ├── templates/
  │     └── index.html
  └── server.py
"""
import os
import sys
import json
import threading

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, jsonify, render_template

HERE = os.path.dirname(os.path.abspath(__file__))

# Updated paths to match your subfolder structure
MODEL_PATH = os.path.join(HERE, "model", "efficientnet_b0_waste_10class.keras")
CLASSES_PATH = os.path.join(HERE, "model", "classes_10class.json")
INDEX_PATH = os.path.join(HERE, "templates", "index.html")
IMG = 224   # must match training

# Verify all required files exist before starting
for p in (MODEL_PATH, CLASSES_PATH, INDEX_PATH):
    if not os.path.exists(p):
        sys.exit(f"Missing file: {os.path.abspath(p)}. Check your folder structure.")

import tensorflow as tf  # noqa: E402

print("Loading model (about 10 seconds)...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
with open(CLASSES_PATH) as f:
    classes = json.load(f)

if model.output_shape[-1] != len(classes):
    sys.exit(f"Model has {model.output_shape[-1]} outputs but classes file has {len(classes)} names.")

model.predict(np.zeros((1, IMG, IMG, 3), np.float32), verbose=0)   # warm-up
print("Model ready.")

# ---------------------------------------------------------------------------
# Disposal advice (reusable / recyclable / organic / hazardous)
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.60   # below this, we don't give advice

DISPOSAL_INFO = {
    "organic":    {"categories": ["Organic"],                "tip": "Compost it or put it in a green/food waste bin."},
    "paper":      {"categories": ["Recyclable"],             "tip": "Keep it dry and clean, then place it in the paper recycling bin."},
    "cardboard":  {"categories": ["Recyclable", "Reusable"], "tip": "Flatten it for recycling, or reuse the box for storage or shipping."},
    "plastic":    {"categories": ["Recyclable", "Reusable"], "tip": "Rinse it and check the recycling number. Containers can often be reused."},
    "glass":      {"categories": ["Recyclable", "Reusable"], "tip": "Jars and bottles are great for reuse. Otherwise, take them to a glass recycling point."},
    "metal":      {"categories": ["Recyclable"],             "tip": "Rinse cans and tins and put them in the metal recycling bin or sell as scrap."},
    "textile":    {"categories": ["Reusable", "Recyclable"], "tip": "Donate or resell if in good condition. Worn-out fabric can go to textile recycling."},
    "e-waste":    {"categories": ["Reusable", "Recyclable"], "tip": "Never bin it. Repair or donate working devices, otherwise use an e-waste collection point."},
    "automobile": {"categories": ["Reusable", "Recyclable"], "tip": "Car parts can often be resold or refurbished. Take scrap to an authorized scrapyard."},
    "hazardous":  {"categories": ["Hazardous"],              "tip": "Do NOT mix with regular waste. Take it to a hazardous waste drop-off point."},
}

# Safety check: every class the model can output must have an entry
_missing = [c for c in classes if c not in DISPOSAL_INFO]
if _missing:
    sys.exit(f"DISPOSAL_INFO is missing entries for: {_missing}")

lock = threading.Lock()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024   # 15 MB upload limit


@app.get("/")
def index():
    # Renders index.html from the templates/ folder automatically
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(ok=True, classes=classes)


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image was uploaded."), 400
    try:
        img = Image.open(file.stream)
        # same preprocessing as training: RGB, 224x224, raw 0-255 pixels
        img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file isn't a readable image."), 400

    x = np.asarray(img, dtype=np.float32)[None]
    with lock:
        probs = model.predict(x, verbose=0)[0]
    order = np.argsort(probs)[::-1][:3]
    top = [{"label": classes[i], "prob": float(probs[i])} for i in order]

    # Work out the disposal category for the best match
    best = top[0]
    if best["prob"] < CONFIDENCE_THRESHOLD:
        categories = ["Uncertain"]
        tip = "Not confident about this one. Try a clearer photo with a plain background."
    else:
        info = DISPOSAL_INFO[best["label"]]
        categories = info["categories"]
        tip = info["tip"]

    return jsonify(top=top, categories=categories, tip=tip)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is too large (15 MB max)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)