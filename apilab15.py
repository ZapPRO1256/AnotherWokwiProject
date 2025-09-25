# api_flask.py
import numpy as np
import tensorflow as tf
import joblib
from flask import Flask, request, jsonify

# --- Завантажуємо модель і scaler ---
model = tf.keras.models.load_model("env_model.h5")
scaler = joblib.load("scaler.pkl")

# --- Класи ---
CLASSES = ["clean_air", "polluted", "humid_hot", "smoky"]

# --- Flask app ---
app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        temp = float(data["temp"])
        hum = float(data["hum"])
        gas = float(data["gas"])
    except Exception as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    # Масштабуємо дані
    X = scaler.transform([[temp, hum, gas]])
    probs = model.predict(X)[0]
    idx = int(np.argmax(probs))

    return jsonify({
        "class": CLASSES[idx],
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
