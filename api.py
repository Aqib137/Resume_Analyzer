from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

# ✅ CREATE APP FIRST
app = FastAPI()

# ✅ Load model
MODEL_PATH = os.path.join("model", "model.pkl")
model_obj = joblib.load(MODEL_PATH)

pipeline = model_obj["pipeline"]
encoder = model_obj["label_encoder"]

# ✅ Input schema
class TextInput(BaseModel):
    text: str

# ✅ Health check
@app.get("/")
def home():
    return {"message": "Resume Analyzer API is running"}

# ✅ Prediction endpoint
@app.post("/predict")
def predict(data: TextInput):

    if not data.text or not data.text.strip():
        return {"error": "Empty input"}

    try:
        text = [data.text]
        probs = pipeline.predict_proba(text)[0]

        top_k = 3
        top_indices = probs.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            label = encoder.inverse_transform([idx])[0]
            confidence = float(probs[idx])

            results.append({
                "label": label,
                "confidence": confidence
            })

        return {
            "input": data.text,
            "top_predictions": results
        }

    except Exception as e:
        return {
            "error": "Prediction failed",
            "details": str(e)
        }