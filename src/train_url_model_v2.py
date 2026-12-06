import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "phishshield_url_model_v2.pkl"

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

print("Loading dataset...")

data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

# Convert ARFF byte values into integers
df = df.apply(
    lambda col: col.map(
        lambda x: int(x.decode("utf-8"))
        if isinstance(x, bytes) else int(x)
    )
)

X = df[selected_features]
y = df["Result"]

# Split 1: 80% for training/validation, 20% untouched test data
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split 2: 60% training, 20% validation, 20% test overall
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

print("\nTraining model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Select a threshold using validation data only
phishing_index = list(model.classes_).index(-1)
val_probabilities = model.predict_proba(X_val)[:, phishing_index]

candidate_thresholds = np.arange(0.10, 0.81, 0.01)

best_threshold = 0.50
best_precision = -1
best_recall = 0

print("\nSelecting threshold using validation data...")
print("Selection rule: highest phishing precision with recall >= 90%")

for threshold in candidate_thresholds:
    val_predictions = np.where(
        val_probabilities >= threshold,
        -1,
        1
    )

    precision = precision_score(
        y_val,
        val_predictions,
        pos_label=-1,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        pos_label=-1,
        zero_division=0
    )

    if recall >= 0.90 and precision > best_precision:
        best_threshold = threshold
        best_precision = precision
        best_recall = recall

print("\nSelected threshold:", round(best_threshold, 2))
print("Validation phishing precision:", round(best_precision * 100, 2), "%")
print("Validation phishing recall:", round(best_recall * 100, 2), "%")

# Evaluate only once on the untouched test set
print("\nEvaluating on untouched test data...")

test_probabilities = model.predict_proba(X_test)[:, phishing_index]

test_predictions = np.where(
    test_probabilities >= best_threshold,
    -1,
    1
)

print("\n===== FINAL TEST PERFORMANCE =====")
print("Accuracy:", round(accuracy_score(y_test, test_predictions) * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=[-1, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )
)

print("\nConfusion Matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, test_predictions, labels=[-1, 1]))

# Save as a new model file; keep the existing model untouched
joblib.dump(
    {
        "model": model,
        "features": selected_features,
        "threshold": float(best_threshold)
    },
    MODEL_PATH
)

print("\nNew model saved successfully!")
print("Location:", MODEL_PATH)
print("\nTraining and evaluation completed.")