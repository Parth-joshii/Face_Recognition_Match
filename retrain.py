"""
retrain.py - Retrain CNN
"""

import os
import shutil
from datetime import datetime
from cnn_model import train_cnn_model


def auto_retrain():
    # Backup existing model
    if os.path.exists("cnn_face_model.keras"):
        os.makedirs("model_backups", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy("cnn_face_model.keras", f"model_backups/cnn_model_{timestamp}.keras")
        if os.path.exists("cnn_label_encoder.pkl"):
            shutil.copy("cnn_label_encoder.pkl", f"model_backups/label_encoder_{timestamp}.pkl")
        print("Backed up old model.")

    # Retrain the model
    train_cnn_model()


if __name__ == "__main__":
    auto_retrain()