# diagnose_dataset.py
#!/usr/bin/env python3
"""
Diagnose dataset issues
"""

import cv2
import os
import numpy as np
from utils import detect_faces, get_face_embedding

def diagnose_dataset():
    """Diagnose issues with the dataset"""
    data_dir = "face_data"
    
    if not os.path.exists(data_dir):
        print("Error: face_data directory not found!")
        return
    
    print("=" * 60)
    print("DATASET DIAGNOSIS")
    print("=" * 60)
    
    total_images = 0
    processed_images = 0
    failed_images = 0
    
    for person_name in os.listdir(data_dir):
        person_dir = os.path.join(data_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
            
        print(f"\nDiagnosing: {person_name}")
        print("-" * 40)
        
        person_images = 0
        person_processed = 0
        
        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            person_images += 1
            total_images += 1
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"  ✗ Cannot read: {img_name}")
                failed_images += 1
                continue
            
            # Detect faces
            faces, gray = detect_faces(img)
            
            if len(faces) == 0:
                print(f"  ✗ No face detected: {img_name}")
                failed_images += 1
                continue
            
            # Extract features
            try:
                features = get_face_embedding(img)
                if features is not None:
                    person_processed += 1
                    processed_images += 1
                    print(f"  ✓ Processed: {img_name} (features: {len(features)})")
                else:
                    print(f"  ✗ No features: {img_name}")
                    failed_images += 1
            except Exception as e:
                print(f"  ✗ Error processing {img_name}: {e}")
                failed_images += 1
        
        print(f"  Success rate: {person_processed}/{person_images} images")
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS SUMMARY")
    print("=" * 60)
    print(f"Total images: {total_images}")
    print(f"Successfully processed: {processed_images}")
    print(f"Failed: {failed_images}")
    
    if total_images > 0:
        success_rate = (processed_images / total_images) * 100
        print(f"Success rate: {success_rate:.1f}%")
    
    if processed_images == 0:
        print("\n❌ No images could be processed! Check:")
        print("1. Image formats (should be .png, .jpg, .jpeg)")
        print("2. Face visibility in images")
        print("3. Lighting conditions")
        print("4. Webcam/camera quality")

if __name__ == "__main__":
    diagnose_dataset()