import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from utils import load_dataset
import os

def train_model():
    """Train a face recognition model"""
    data_dir = "face_data"
    
    # Load dataset
    print("Loading dataset...")
    data, labels = load_dataset(data_dir)
    
    if len(data) == 0:
        print("Error: No training data available. Please collect data first.")
        return
    
    # Check if we have enough samples for at least two classes
    unique_labels = set(labels)
    if len(unique_labels) < 1:
        print("Error: Need at least one person for training.")
        return
    
    print(f"Training with {len(data)} images of {len(unique_labels)} people: {list(unique_labels)}")
    
    # Convert labels to numerical values
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    numerical_labels = np.array([label_to_id[label] for label in labels])
    
    # For single person, we need to handle differently
    if len(unique_labels) == 1:
        print("Warning: Only one person in dataset. Creating binary classification...")
        # Convert to binary classification (person vs unknown)
        x_train, x_test, y_train, y_test = train_test_split(
            data, [1] * len(data), test_size=0.2, random_state=42
        )
    else:
        # Split data into training and testing sets
        x_train, x_test, y_train, y_test = train_test_split(
            data, numerical_labels, test_size=0.2, shuffle=True, stratify=numerical_labels, random_state=42
        )
    
    # Save training features for similarity calculation
    training_data = {
        'features': np.array(data),
        'labels': numerical_labels,
        'label_mapping': {v: k for k, v in label_to_id.items()}  # id -> name mapping
    }

    with open("training_features.pkl", "wb") as f:
        pickle.dump(training_data, f)
    print("Training features saved for similarity calculation.")

    # Train model
    print("Training model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    
    # Evaluate
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save model
    try:
        with open("face_model.pkl", "wb") as f:
            pickle.dump(model, f)
        print("Model saved successfully as 'face_model.pkl'")
    except Exception as e:
        print(f"Error saving model: {e}")
        return
    
    print(f"Model trained successfully! Accuracy: {accuracy:.2f}")
    print("You can now use Option 3 for face recognition!")

def incremental_train(new_data, new_labels):
    """Incrementally train the model with new data"""
    try:
        # Load existing model
        with open("face_model.pkl", "rb") as f:
            model = pickle.load(f)
        
        # Load existing training features
        with open("training_features.pkl", "rb") as f:
            training_data = pickle.load(f)
        
        # Add new data to existing features
        training_data['features'] = np.vstack([training_data['features'], new_data])
        
        # Update labels and mapping
        existing_labels = set(training_data['label_mapping'].values())
        new_unique_labels = set(new_labels) - existing_labels
        
        if new_unique_labels:
            # Add new labels to mapping
            next_id = max(training_data['label_mapping'].keys()) + 1
            for new_label in new_unique_labels:
                training_data['label_mapping'][next_id] = new_label
                next_id += 1
        
        # Convert all labels to numerical
        id_to_label = {v: k for k, v in training_data['label_mapping'].items()}
        numerical_labels = np.array([id_to_label[label] for label in np.concatenate([training_data['labels'], new_labels])])
        
        training_data['labels'] = numerical_labels
        
        # Retrain the model
        model.fit(training_data['features'], numerical_labels)
        
        # Save updated model and features
        with open("face_model.pkl", "wb") as f:
            pickle.dump(model, f)
        
        with open("training_features.pkl", "wb") as f:
            pickle.dump(training_data, f)
        
        print("Model incrementally updated with new data!")
        
    except Exception as e:
        print(f"Error in incremental training: {e}")
        # Fall back to full retraining
        train_model()

if __name__ == "__main__":
    train_model()