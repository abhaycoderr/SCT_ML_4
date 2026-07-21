# Hand Gesture Recognition System using MediaPipe & Machine Learning

A real-time **Hand Gesture Recognition** project.

This project enables **contactless control** using simple hand gestures captured from a webcam.

---

## 📋 Project Overview

This project demonstrates how to build a complete **hand gesture recognition pipeline** using:

- **MediaPipe Hands** (Google) for fast and accurate hand landmark detection
- **Classical Machine Learning** (Random Forest) for gesture classification
- **OpenCV** for real-time video processing

Instead of using heavy deep learning models (like CNNs), this approach uses **lightweight landmark-based features**, making it fast, efficient, and runnable even on basic laptops.

### Why This Project?
- Simple yet effective for real-world applications (virtual mouse, smart home control, accessibility tools, etc.)
- Fast training and inference
- Easy to customize with your own gestures
- Great learning experience in computer vision + ML pipelines

---

## 🎯 Achieved Performance

- **Model**: Random Forest Classifier
- **Dataset**: LeapGestRecog (10 gesture classes, ~2000+ images)
- **Accuracy**: **~98.5%** (on test set)
- **Features**: 63 (21 hand landmarks × x, y, z coordinates)
- **Training Time**: Under 1 minute on a standard CPU

> *Note: Accuracy may vary slightly depending on lighting, hand orientation, and background. Real-time performance is very smooth at 30+ FPS.*

---

## 🔄 Project Flow (Step-by-Step)

1. **Data Collection**  
   Images are organized in folders where each folder name represents a gesture class.

2. **Landmark Extraction**  
   MediaPipe processes each image → extracts **21 3D landmarks** (63 normalized coordinates).

3. **Feature Engineering**  
   Landmarks are flattened into a numeric feature vector.

4. **Model Training**  
   Random Forest classifier is trained on the feature vectors with corresponding labels.

5. **Real-time Inference**  
   Webcam feed → MediaPipe landmarks → Model prediction → Display gesture name with confidence.

---

## 📁 Repository Structure

```bash
SCT_ML_4/
├── data/
│   └── leapGestRecog/              # Original dataset (10 gesture classes)
│       └── leapGestRecog/
│           ├── 00/                 # Gesture 0
│           ├── 01/                 # Gesture 1
│           └── ...                 # Up to 09
├── models/                         # (Auto-generated)
│   ├── hand_gesture_model.pkl
│   └── landmark_cache.pkl
├── train_landmark_classifier.py    # Training script
├── realtime_infer.py               # Real-time webcam demo
├── requirements.txt
└── README.md



Install Dependencies:
pip install -r requirements.txt



Train the Model;
python train_landmark_classifier.py

This will:

Extract landmarks from all images
Train the Random Forest model
Save the model and classes
Show training accuracy





Dataset Information

Name: LeapGestRecog
Gestures: 10 different hand poses
Subjects: 10 people (5 male, 5 female)
Format: Infrared images captured using Leap Motion sensor
Total Images: Approximately 20,000 (but we use a subset)

Each gesture folder contains multiple images from different angles and subjects






