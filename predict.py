import joblib

# Load model
model = joblib.load("model/model.pkl")
pipeline = model["pipeline"]
encoder = model["label_encoder"]

# Test input
text = ["Python machine learning deep learning"]

# Get probabilities
probs = pipeline.predict_proba(text)[0]

if probs.max() < 0.4:
    print("\n⚠️ Low confidence prediction")

# Top 3 predictions
top_k = 3
top_indices = probs.argsort()[-top_k:][::-1]

print("\nTop Predictions:\n")

for idx in top_indices:
    label = encoder.inverse_transform([idx])[0]
    confidence = probs[idx]
    print(f"{label} → {confidence:.4f}")