"""
main.py - Train face recognition using embeddings + SVM
"""

import pickle
import os
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from utils import load_embeddings


def train_model():
    print("Extracting embeddings from dataset...")
    X, y, le = load_embeddings("face_data")

    if X.size == 0:
        print("No embeddings found. Collect data first.")
        return

    print(f"Training SVM on {len(X)} samples, {len(set(y))} classes.")

    model = SVC(kernel="linear", probability=True)
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"Training accuracy: {acc:.2f}")

    with open("svm_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("label_map.pkl", "wb") as f:
        pickle.dump(le, f)

    print("Saved svm_model.pkl and label_map.pkl")


if __name__ == "__main__":
    train_model()