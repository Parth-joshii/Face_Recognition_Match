"""
cnn_model.py - CNN model for face recognition
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from utils import load_dataset


def create_cnn_model(input_shape=(100, 100, 3), num_classes=2):
    """Create a CNN model for face recognition"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_cnn_model():
    """Train the CNN model"""
    print("Loading dataset for CNN training...")
    X, y, le = load_dataset("face_data")
    
    if X.size == 0:
        print("No training data found. Please collect data first.")
        return None, None
    
    num_classes = y.shape[1]
    print(f"Training CNN on {len(X)} samples, {num_classes} classes.")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
    )
    
    # Create model
    model = create_cnn_model(input_shape=X.shape[1:], num_classes=num_classes)
    
    # Callbacks
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True),
        ModelCheckpoint('best_cnn_model.keras', save_best_only=True)
    ]
    
    # Train model
    print("Training CNN model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Save the final model
    model.save('cnn_face_model.keras')
    
    # Save label encoder
    with open('cnn_label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    
    # Save training history
    with open('training_history.pkl', 'wb') as f:
        pickle.dump(history.history, f)
    
    print("CNN model saved as 'cnn_face_model.keras'")
    return model, le


def load_cnn_model():
    """Load the trained CNN model and label encoder"""
    if not os.path.exists('cnn_face_model.keras'):
        print("No trained CNN model found.")
        return None, None
    
    from tensorflow.keras.models import load_model
    model = load_model('cnn_face_model.keras')
    
    if os.path.exists('cnn_label_encoder.pkl'):
        with open('cnn_label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
    else:
        le = None
    
    return model, le


if __name__ == "__main__":
    train_cnn_model()