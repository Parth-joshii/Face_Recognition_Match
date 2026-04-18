"""
collect_data.py - Capture face images for training (cropped faces only)
"""

import cv2
import os
from utils import ensure_dir, detect_faces


def collect_data(person_name, dataset_size=50):
    """Capture images from webcam and save cropped faces"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    data_dir = "face_data"
    ensure_dir(data_dir)
    person_dir = os.path.join(data_dir, person_name)
    ensure_dir(person_dir)

    count = len([f for f in os.listdir(person_dir) if f.endswith(".png")])
    print(f"Collecting data for {person_name}...")
    print("Press SPACE to capture, Q to quit")

    while count < dataset_size:
        ret, frame = cap.read()
        if not ret:
            break

        faces, gray = detect_faces(frame)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(frame, f"Captured: {count}/{dataset_size}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Collecting Data", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):  # SPACE
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    face_crop = gray[y:y + h, x:x + w]
                    face_crop = cv2.resize(face_crop, (100, 100))
                    img_path = os.path.join(person_dir, f"{person_name}_{count}.png")
                    cv2.imwrite(img_path, face_crop)
                    count += 1
                    print(f"Captured {img_path}")
            else:
                print("No face detected.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Data collection complete. Total images: {count}")


def add_images_from_folder(person_name, folder_path):
    """Add existing images from a folder to the dataset"""
    if not os.path.exists(folder_path):
        print(f"Error: Folder {folder_path} does not exist.")
        return
    
    data_dir = "face_data"
    ensure_dir(data_dir)
    person_dir = os.path.join(data_dir, person_name)
    ensure_dir(person_dir)
    
    count = len([f for f in os.listdir(person_dir) if f.endswith(".png")])
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read image: {img_path}")
            continue
            
        faces, gray = detect_faces(img)
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                face_crop = gray[y:y + h, x:x + w]
                face_crop = cv2.resize(face_crop, (100, 100))
                save_path = os.path.join(person_dir, f"{person_name}_{count}.png")
                cv2.imwrite(save_path, face_crop)
                count += 1
                print(f"Added {save_path}")
        else:
            print(f"No face detected in {img_name}")
    
    print(f"Added {count} images for {person_name}")


if __name__ == "__main__":
    person = input("Enter your name: ").strip()
    if person:
        collect_data(person)