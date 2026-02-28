import base64
import io
import os
import sys

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

app = Flask(__name__, static_folder="static")
model = None


def load_model():
    global model
    from tensorflow import keras

    model_path = "model/mnist_cnn.keras"
    if not os.path.exists(model_path):
        print("ERROR: Model not found at model/mnist_cnn.keras")
        print("Run 'python train.py' first to train the model.")
        sys.exit(1)
    model = keras.models.load_model(model_path)
    print("Model loaded successfully.")


def preprocess_image(image_data: str) -> np.ndarray:
    """Decode base64 image, center digit, convert to 28x28 grayscale, normalize."""
    # Strip data URL prefix if present
    if "," in image_data:
        image_data = image_data.split(",")[1]

    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale

    # Find bounding box of the drawn digit (non-black pixels)
    arr = np.array(image)
    coords = np.argwhere(arr > 20)  # threshold to ignore noise
    if coords.size == 0:
        # Empty image, return zeros
        return np.zeros((1, 28, 28, 1), dtype="float32")

    # Crop to bounding box of the digit
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    digit_crop = image.crop((x_min, y_min, x_max + 1, y_max + 1))

    # Fit into a square with padding (like MNIST format)
    w, h = digit_crop.size
    max_dim = max(w, h)
    # Add 30% padding around the digit
    padded_size = int(max_dim * 1.3)
    square = Image.new("L", (padded_size, padded_size), 0)
    paste_x = (padded_size - w) // 2
    paste_y = (padded_size - h) // 2
    square.paste(digit_crop, (paste_x, paste_y))

    # Resize to 28x28 (MNIST size)
    image = square.resize((28, 28), Image.LANCZOS)

    arr = np.array(image).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image data provided"}), 400

    img = preprocess_image(data["image"])
    predictions = model.predict(img, verbose=0)[0]
    digit = int(np.argmax(predictions))
    confidence = float(predictions[digit])

    return jsonify({"digit": digit, "confidence": round(confidence, 4)})


load_model()

if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", 5001)))
