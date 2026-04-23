# 💳 End-to-End Credit Scoring MLOps Pipeline

This project demonstrates a complete Machine Learning lifecycle, from data cleaning and handling class imbalance to experiment tracking and production deployment.

## 🚀 Key Features
* **Data Engineering:** Cleaned and processed 300k+ records from the Home Credit Default Risk dataset.
* **Class Imbalance Management:** Optimized model performance for minority classes (defaulters) using balanced class weighting, improving recall significantly.
* **Experiment Tracking:** Integrated **MLflow** to monitor hyperparameters, metrics (Accuracy, F1-Score), and versioned model artifacts.
* **REST API Deployment:** Built a real-time prediction service using **FastAPI** to serve model inferences.

## 🛠️ Tech Stack
* **Language:** Python
* **ML Library:** Scikit-Learn
* **Tracking:** MLflow
* **Deployment:** FastAPI & Uvicorn

## 📋 How to Run
1. **Setup:** `pip install -r requirements.txt`
2. **Train & Track:** `python train_model.py`
3. **Start API:** `uvicorn api_service:app --reload`