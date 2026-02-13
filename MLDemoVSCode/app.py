import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from flask import Flask, render_template, request
import joblib
import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from utils.feature_extractor import feature_extractor

# -------------------- APP SETUP -------------------- #

app = Flask(__name__)

# Create static folder if it doesn't exist
if not os.path.exists("static"):
    os.makedirs("static")

# Load trained model
model = joblib.load("models/best_model.pkl")

labels = ["Electric Bus 🚌", "Electric Car 🚗"]

# -------------------- PREDICTION FUNCTION -------------------- #

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    feature = feature_extractor.predict(img, verbose=0)
    pred = model.predict(feature)[0]

    return labels[pred]

# -------------------- ROUTE -------------------- #

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html", result="No file uploaded")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", result="Please select an image")

        # Save uploaded image
        path = os.path.join("static", "test.jpg")
        file.save(path)

        # Predict
        result = predict_image(path)

        return render_template("index.html", result=result)

    return render_template("index.html", result="Upload an EV image")

# -------------------- RUN -------------------- #

if __name__ == "__main__":
    app.run(debug=True)

