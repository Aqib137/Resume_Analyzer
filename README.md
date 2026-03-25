# 🚀 Resume Analyzer API

A machine learning API that classifies resumes into job roles using NLP (TF-IDF + Logistic Regression).

---

## 🌐 Live Demo

- API Base URL:  
  https://resume-analyzer-z7vy.onrender.com/

- Swagger Docs:  
  https://resume-analyzer-z7vy.onrender.com/docs

---

## ⚡ Example Request

POST `/predict`

```json
{
  "text": "Python machine learning deep learning"
}
```

## ✅ Example Response

```json
{
  "prediction": "Data Science"
}
```

---

## 🧠 How It Works

1. Input text (resume)
2. TF-IDF vectorization
3. Logistic Regression classification
4. Label decoding
5. API response via FastAPI

---

## 🛠 Tech Stack

- Python
- FastAPI
- Scikit-learn
- Pandas
- Uvicorn
- Joblib
- Render (Deployment)

---

## 🧪 Run Locally

```bash
git clone https://github.com/Aqib137/Resume_Analyzer.git
cd Resume_Analyzer

pip install -r requirements.txt

python train.py

uvicorn api:app --reload
```

Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🚀 Deployment

Deployed on Render:

```bash
uvicorn api:app --host 0.0.0.0 --port 10000
```

---

## Features

- Resume classification using TF-IDF + Logistic Regression
- REST API using FastAPI
- Top-K predictions with confidence scores
- Deployed on Render

## Project structure

- `api.py` - FastAPI app for prediction endpoints.
- `train.py` - Train a model on `data/resume.csv`; saves `model/model.pkl`.
- `predict.py` - API client (FastAPI) loading model and providing `/predict`.
- `test_dataset.py` - Quick dataset inspection script.
- `data/resume.csv` - Resume dataset with `Resume` text and `Category` label.
- `model/` - Saved model artifacts (`model.pkl`).

## Requirements

- Python 3.8+
- `pip install -r requirements.txt`

## Setup

1. Create virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train model

```bash
python train.py
```

This loads `data/resume.csv`, trains a TF-IDF + Logistic Regression pipeline, evaluates accuracy and F1 score, then saves `model/model.pkl`.

## Inspect data

```bash
python test_dataset.py
```

## Run API

The `predict.py` script is a FastAPI app and exposes endpoints (assuming it runs as `uvicorn predict:app --reload`).

```bash
uvicorn predict:app --reload --host 0.0.0.0 --port 8000
```

### API endpoints

- `GET /` -> health check
- `POST /predict` -> classify resume text

Sample request body:

```json
{
  "text": "Experienced Python developer with machine learning and NLP experience..."
}
```

Sample response:

```json
{
  "input": "...",
  "top_predictions": [
    {"label": "Data Scientist", "confidence": 0.72},
    {"label": "Machine Learning Engineer", "confidence": 0.18},
    {"label": "Software Engineer", "confidence": 0.10}
  ]
}
```

## Notes

- `api.py` is currently empty and can be used for a separate REST API wrapper if needed.
- `train.py` uses `latin-1` encoding for CSV loading to avoid encoding errors.
- Update dataset and label mapping as needed.

---

⚠️ Note: This is a baseline model. Future improvements include:
- Larger dataset
- Better feature engineering
- Confidence scoring
- Resume-job matching
