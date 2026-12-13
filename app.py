import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)

# Load the trained model and the class names saved from Colab
model = tf.keras.models.load_model("tomato_model.keras")
with open("class_names.json") as f:
    class_names = json.load(f)

# "Tomato___Early_blight" -> "Early blight"
pretty = [c.replace("Tomato___", "").replace("_", " ") for c in class_names]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No image was uploaded."), 400
    try:
        img = Image.open(file.stream).convert("RGB").resize((224, 224))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file is not a readable image."), 400

    # Raw 0-255 pixels: the model rescales/preprocesses inside itself
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)
    probs = model.predict(arr, verbose=0)[0]
    top = probs.argsort()[::-1][:3]
    return jsonify(results=[
        {"label": pretty[i], "confidence": float(probs[i])} for i in top
    ])


if __name__ == "__main__":
    app.run(port=5000, debug=False)
