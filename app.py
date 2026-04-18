from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import cv2
import numpy as np
import pickle
import threading
from werkzeug.utils import secure_filename
from cnn_model import load_cnn_model
from recognize_faces import predict_face
from retrain import auto_retrain
from utils import ensure_dir

app = Flask(__name__)
CORS(app)

# Configurations
UPLOAD_FOLDER = 'uploads'
DATASET_FOLDER = 'face_data'
RETRAIN_THRESHOLD = 5
new_images_count = 0

ensure_dir(UPLOAD_FOLDER)
ensure_dir(DATASET_FOLDER)

# Global model and label encoder
model, le = load_cnn_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, le, new_images_count
    
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    person_name = request.form.get('name', 'Anonymous')
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if person_name == 'Anonymous' or not person_name.strip():
        return jsonify({"error": "Name is required for prediction and learning"}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Read image for prediction
        image = cv2.imread(filepath)
        if image is None:
            return jsonify({"error": "Invalid image file"}), 400

        # Run prediction
        if model is None or le is None:
            # Reload model case by case if not loaded initially
            model, le = load_cnn_model()
            
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500

        results = predict_face(image, model, le)
        
        # Save photo to dataset if person_name is provided
        if person_name != 'Anonymous':
            person_dir = os.path.join(DATASET_FOLDER, f"{person_name} images")
            ensure_dir(person_dir)
            save_path = os.path.join(person_dir, f"{secure_filename(person_name)}_{len(os.listdir(person_dir))}.jpg")
            cv2.imwrite(save_path, image)
            new_images_count += 1
            
            # Check for retraining
            if new_images_count >= RETRAIN_THRESHOLD:
                print(f"Triggering auto-retrain (count: {new_images_count})")
                threading.Thread(target=run_retraining).start()
                new_images_count = 0

        response = {
            "matches": results,
            "training_soon": new_images_count > 0,
            "progress": (new_images_count / RETRAIN_THRESHOLD) * 100
        }
        return jsonify(response)

import base64

@app.route('/predict_frame', methods=['POST'])
def predict_frame():
    global model, le
    
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image data"}), 400

    # Decode base64 image
    try:
        header, encoded = data['image'].split(",", 1)
        image_data = base64.b64decode(encoded)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"error": f"Invalid image data: {str(e)}"}), 400

    if image is None:
        return jsonify({"error": "Could not decode image"}), 400

    # Run prediction
    if model is None or le is None:
        model, le = load_cnn_model()
            
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    results = predict_face(image, model, le)
    
    return jsonify({"matches": results})

def run_retraining():

    global model, le
    print("Background retraining started...")
    auto_retrain()
    # Reload model and label encoder after retraining
    model, le = load_cnn_model()
    print("Background retraining completed and model reloaded.")

if __name__ == '__main__':
    app.run(debug=True, port=5000)
