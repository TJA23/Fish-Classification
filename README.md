🐟 Multiclass Fish Image Classification

📌 Problem Statement

This project focuses on classifying fish images into multiple categories using deep learning.
Two approaches are explored:
	1.	CNN trained from scratch
	2.	Transfer Learning with pre-trained models (VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0)

The goal is to identify the best-performing architecture, save the trained models, and deploy a Streamlit-based web application for real-time fish classification.

⸻

🎯 Business Use Cases
	•	Enhanced Accuracy – Compare architectures to find the most effective model for fish classification.
	•	Deployment Ready – Interactive web app for quick predictions from user-uploaded images.
	•	Model Comparison – Comprehensive evaluation to select the optimal model for production use.

⸻

🛠️ Approach

1️⃣ Data Preprocessing & Augmentation
	•	Rescale images to [0, 1] range.
	•	Apply augmentation: rotation, zoom, flipping.
	•	Load dataset using ImageDataGenerator for efficient processing.

2️⃣ Model Training
	•	Train a CNN from scratch.
	•	Fine-tune 5 pre-trained models:
	•	VGG16
	•	ResNet50
	•	MobileNet
	•	InceptionV3
	•	EfficientNetB0
	•	Save best accuracy model in .h5 or .pkl format.

3️⃣ Model Evaluation
	•	Metrics: Accuracy, Precision, Recall, F1-score.
	•	Confusion matrix for class-level performance.
	•	Plot training history (accuracy & loss).

4️⃣ Deployment
	•	Streamlit Web App:
	•	Upload fish images.
	•	Display predicted category & confidence scores.
