"""
recognize_faces.py - Real-time Recognition using CNN
"""

import cv2
import os
import numpy as np
from utils import detect_faces, preprocess_image
from cnn_model import load_cnn_model


def predict_face(frame, model, le):
    """
    Predict faces in a single frame/image
    Returns a list of dictionaries with name and confidence
    """
    faces, _ = detect_faces(frame)
    results = []

    for (x, y, w, h) in faces:
        # Extract face region
        face_region = frame[y:y+h, x:x+w]
        
        # Preprocess for CNN
        processed_face = preprocess_image(face_region)
        processed_face = np.expand_dims(processed_face, axis=0)  # Add batch dimension
        
        # Predict
        predictions = model.predict(processed_face, verbose=0)
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        
        # Get label
        if le:
            name = le.inverse_transform([predicted_class])[0]
        else:
            name = f"Class {predicted_class}"
        
        results.append({
            "name": name,
            "confidence": float(confidence),
            "bbox": (int(x), int(y), int(w), int(h))
        })
    
    return results


def recognize_faces():
    model, le = load_cnn_model()
    
    if model is None or le is None:
        print("No trained CNN model found. Please train the model first.")
        return

    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Webcam not accessible.")
        return

    print("CNN Recognition started (Press Q to quit).")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = predict_face(frame, model, le)

        for result in results:
            x, y, w, h = result["bbox"]
            name = result["name"]
            confidence = result["confidence"]
            
            # Draw rectangle and label
            color = (0, 255, 0) if confidence > 0.7 else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            label = f"{name} ({confidence:.2f})"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Recognition (CNN)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize_faces()
   