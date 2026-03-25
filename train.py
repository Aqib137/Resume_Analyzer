import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

# 1. Load data
df = pd.read_csv("data/resume.csv", encoding="latin-1")

# 2. Clean text
df["Resume"] = df["Resume"].str.lower()

# 3. Features and labels
X = df["Resume"]
y = df["Category"]

# 4. Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.5, random_state=42
)

# 6. Pipeline (TF-IDF + Model)
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=1000))
])

# 7. Train
pipeline.fit(X_train, y_train)

# 8. Predict
y_pred = pipeline.predict(X_test)

# 9. Evaluate
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="weighted")

print("Accuracy:", acc)
print("F1 Score:", f1)

# 10. Save model
joblib.dump({
    "pipeline": pipeline,
    "label_encoder": encoder
}, "model/model.pkl")

print("Model saved to model/model.pkl")