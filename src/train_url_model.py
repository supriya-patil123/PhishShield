
import pandas as pd
import joblib

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

# Convert byte values into integers
df = df.apply(
    lambda col: col.map(
        lambda x: int(x.decode("utf-8"))
        if isinstance(x, bytes) else int(x)
    )
)

# Features selected for URL-based analysis
selected_features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "port",
    "HTTPS_token",
    
]

X = df[selected_features]
y = df["Result"]

print("Dataset loaded!")
print("Selected features:", len(selected_features))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining URL-based Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== URL MODEL PERFORMANCE =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[-1, 1],
        target_names=["Phishing", "Legitimate"]
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred, labels=[-1, 1]))

# Save URL-based model
model_path = MODEL_DIR / "phishshield_url_model.pkl"

joblib.dump(
    {
        "model": model,
        "features": selected_features
    },
    model_path
)

print("\nURL model saved successfully!")
print("Location:", model_path)

print("\nPhishShield URL model training completed!")
