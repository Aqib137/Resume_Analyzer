# Resume Analyzer

A simple resume classification project using NLP and scikit-learn.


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
