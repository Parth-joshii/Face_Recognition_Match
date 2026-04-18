#!/usr/bin/env python3
"""
Main menu for the CNN Face Recognition System
"""

import os
import sys
import shutil
from datetime import datetime

# ---------------------------
# Utility Functions
# ---------------------------

def clear_screen():
    """Clear the terminal screen"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """Print the menu header"""
    print("=" * 60)
    print("      CNN FACE RECOGNITION SYSTEM")
    print("=" * 60)


# ---------------------------
# Menus
# ---------------------------

def main_menu():
    """Display the main menu"""
    while True:
        clear_screen()
        print_header()
        print("1. Add new person / Collect face data")
        print("2. Train CNN model")
        print("3. Recognize faces (CNN)")
        print("4. Check system status")
        print("5. Monitor for new images (auto-retrain CNN)")
        print("6. View training history")
        print("7. Clear all data and start fresh")
        print("8. Exit")
        print("=" * 60)

        choice = input("Enter your choice (1-8): ").strip()

        if choice == '1':
            add_data_menu()

        elif choice == '2':
            train_model_menu()

        elif choice == '3':
            recognize_faces_menu()

        elif choice == '4':
            check_system_status()
            input("\nPress Enter to continue...")

        elif choice == '5':
            monitor_data_menu()

        elif choice == '6':
            view_training_history()
            input("\nPress Enter to continue...")

        elif choice == '7':
            clear_data_menu()

        elif choice == '8':
            print("Goodbye!")
            break

        else:
            print("Invalid choice. Please try again.")
            input("Press Enter to continue...")


def add_data_menu():
    """Menu for adding face data"""
    clear_screen()
    print_header()
    print("ADD FACE DATA")
    print("=" * 60)
    print("1. Capture new images from webcam")
    print("2. Add existing images from folder")
    print("3. Back to main menu")
    print("=" * 60)

    choice = input("Enter your choice (1-3): ").strip()

    if choice == '1':
        try:
            from collect_data import collect_data
            person_name = input("Enter person's name: ").strip()
            if person_name:
                collect_data(person_name)
            else:
                print("Person name cannot be empty!")
        except Exception as e:
            print(f"Error: {e}")
        input("\nPress Enter to continue...")

    elif choice == '2':
        try:
            from collect_data import add_images_from_folder
            person_name = input("Enter person's name: ").strip()
            folder_path = input("Enter folder path containing images: ").strip()
            if person_name and folder_path:
                add_images_from_folder(person_name, folder_path)
            else:
                print("Person name and folder path are required!")
        except Exception as e:
            print(f"Error: {e}")
        input("\nPress Enter to continue...")

    elif choice == '3':
        return

    else:
        print("Invalid choice!")
        input("Press Enter to continue...")


def train_model_menu():
    """Menu for training the CNN model"""
    clear_screen()
    print_header()
    print("TRAIN CNN MODEL")
    print("=" * 60)

    data_dir = "face_data"
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        print("Error: No data found! Please collect data first.")
        input("Press Enter to continue...")
        return

    print("Training CNN model...")
    try:
        from cnn_model import train_cnn_model
        train_cnn_model()
    except Exception as e:
        print(f"Error training CNN model: {e}")
    input("\nPress Enter to continue...")


def recognize_faces_menu():
    """Menu for face recognition"""
    clear_screen()
    print_header()
    print("RECOGNIZE FACES (CNN)")
    print("=" * 60)

    if not os.path.exists("cnn_face_model.keras"):
        print("No trained CNN model found! Please train the model first.")
        input("Press Enter to continue...")
        return

    try:
        from recognize_faces import recognize_faces
        recognize_faces()
    except Exception as e:
        print(f"Error: {e}")
    input("\nPress Enter to continue...")


def check_system_status():
    """Check the current status of the system"""
    clear_screen()
    print_header()
    print("SYSTEM STATUS")
    print("=" * 60)

    data_dir = "face_data"
    if os.path.exists(data_dir):
        persons = [p for p in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, p))]
        print(f"Persons in dataset: {len(persons)}")

        total_images = 0
        for person in persons:
            person_dir = os.path.join(data_dir, person)
            images = [f for f in os.listdir(person_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            total_images += len(images)
            print(f"  {person}: {len(images)} images")

        print(f"Total images: {total_images}")
    else:
        print("✗ Data directory not found")

    print("-" * 40)

    if os.path.exists("cnn_face_model.keras"):
        model_size = os.path.getsize("cnn_face_model.keras") / 1024
        print(f"✓ CNN Model file exists ({model_size:.1f} KB)")
    else:
        print("✗ CNN Model file not found")

    if os.path.exists("cnn_label_encoder.pkl"):
        le_size = os.path.getsize("cnn_label_encoder.pkl") / 1024
        print(f"✓ Label encoder exists ({le_size:.1f} KB)")
    else:
        print("✗ Label encoder not found")
        
    if os.path.exists("training_history.pkl"):
        history_size = os.path.getsize("training_history.pkl") / 1024
        print(f"✓ Training history exists ({history_size:.1f} KB)")
    else:
        print("✗ Training history not found")


def monitor_data_menu():
    """Menu for monitoring data changes"""
    clear_screen()
    print_header()
    print("AUTO-MONITORING (CNN)")
    print("=" * 60)
    print("This will monitor the face_data folder for new images")
    print("and automatically retrain the CNN model when changes are detected.")
    print("")
    print("Press Ctrl+C to stop monitoring")
    print("=" * 60)

    input("Press Enter to start monitoring...")

    try:
        from monitor import monitor_data_changes
        monitor_data_changes()
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user.")
    except Exception as e:
        print(f"Error: {e}")
    input("\nPress Enter to continue...")


def view_training_history():
    """View training history"""
    clear_screen()
    print_header()
    print("TRAINING HISTORY")
    print("=" * 60)

    if not os.path.exists("training_history.pkl"):
        print("No training history found.")
        return

    try:
        import pickle
        import matplotlib.pyplot as plt
        
        with open("training_history.pkl", "rb") as f:
            history = pickle.load(f)
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history['accuracy'], label='Training Accuracy')
        plt.plot(history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        # Print final metrics
        print(f"Final Training Accuracy: {history['accuracy'][-1]:.4f}")
        print(f"Final Validation Accuracy: {history['val_accuracy'][-1]:.4f}")
        print(f"Final Training Loss: {history['loss'][-1]:.4f}")
        print(f"Final Validation Loss: {history['val_loss'][-1]:.4f}")
        
    except Exception as e:
        print(f"Error displaying training history: {e}")


def clear_data_menu():
    """Menu for clearing all data"""
    clear_screen()
    print_header()
    print("CLEAR ALL DATA")
    print("=" * 60)

    confirm = input("Are you sure you want to continue? (yes/no): ").strip().lower()

    if confirm == 'yes':
        print("\nClearing data...")
        items_to_remove = [
            "face_data",
            "cnn_face_model.keras",
            "best_cnn_model.keras",
            "cnn_label_encoder.pkl",
            "training_history.pkl",
            "recognition_results",
            "model_backups"
        ]

        for item in items_to_remove:
            if os.path.exists(item):
                try:
                    if os.path.isdir(item):
                        shutil.rmtree(item)
                        print(f"✓ Removed directory: {item}")
                    else:
                        os.remove(item)
                        print(f"✓ Removed file: {item}")
                except Exception as e:
                    print(f"✗ Error removing {item}: {e}")
            else:
                print(f"✗ Not found: {item}")

        # Recreate directories
        for directory in ["face_data", "recognition_results", "model_backups"]:
            os.makedirs(directory, exist_ok=True)
            print(f"✓ Created directory: {directory}")

        print("\nAll data has been cleared.")
    else:
        print("Operation cancelled.")

    input("\nPress Enter to continue...")


def check_dependencies():
    """Check if all required dependencies are installed"""
    try:
        import cv2
        import sklearn
        import numpy
        import tensorflow
        import keras
        print("✓ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False


def setup_environment():
    """Setup the environment before starting"""
    directories = ["face_data", "recognition_results", "model_backups"]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")


# ---------------------------
# Main Entry
# ---------------------------
if __name__ == "__main__":
    setup_environment()
    clear_screen()
    print_header()
    print("Checking dependencies...")
    if not check_dependencies():
        print("\nPlease install missing dependencies and restart.")
        input("Press Enter to exit...")
        sys.exit(1)

    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\nApplication interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        input("Press Enter to exit...")