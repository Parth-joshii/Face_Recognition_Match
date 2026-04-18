import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    return faces, gray


def preprocess_image(image, target_size=(100, 100)):
    """Preprocess image for CNN input"""
    if len(image.shape) == 2:  # Grayscale
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:  # RGBA
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    image = cv2.resize(image, target_size)
    image = image.astype('float32') / 255.0  # Normalize
    return image


def load_dataset(data_dir, target_size=(100, 100)):
    """Load dataset for CNN training"""
    images = []
    labels = []
    label_names = []
    
    if not os.path.exists(data_dir):
        return np.array([]), np.array([]), None
        
    persons = [p for p in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, p))]
    if not persons:
        return np.array([]), np.array([]), None

    for person in persons:
        person_dir = os.path.join(data_dir, person)
        image_files = [f for f in os.listdir(person_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        
        for img_file in image_files:
            path = os.path.join(person_dir, img_file)
            image = cv2.imread(path)
            if image is None:
                continue
                
            processed_image = preprocess_image(image, target_size)
            images.append(processed_image)
            labels.append(person)
            label_names.append(person)
    
    if not images:
        return np.array([]), np.array([]), None

    images = np.array(images)
    labels = np.array(labels)
    
    # Encode labels
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    labels_categorical = to_categorical(labels_encoded)
    
    return images, labels_categorical, le


def load_dataset_for_prediction(data_dir, target_size=(100, 100)):
    """Load dataset without one-hot encoding for prediction"""
    images = []
    labels = []
    label_names = []
    
    if not os.path.exists(data_dir):
        return np.array([]), np.array([]), None
        
    persons = [p for p in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, p))]
    if not persons:
        return np.array([]), np.array([]), None

    for person in persons:
        person_dir = os.path.join(person_dir, person)
        image_files = [f for f in os.listdir(person_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        
        for img_file in image_files:
            path = os.path.join(person_dir, img_file)
            image = cv2.imread(path)
            if image is None:
                continue
                
            processed_image = preprocess_image(image, target_size)
            images.append(processed_image)
            labels.append(person)
            label_names.append(person)
    
    if not images:
        return np.array([]), np.array([]), None

    images = np.array(images)
    labels = np.array(labels)
    
    # Encode labels
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    
    return images, labels_encoded, le