
import pandas as pd
import joblib

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_PATH = BASE_DIR / "models" / "phishshield_url_model_v2.pkl"

print("Loading dataset and saved model...")

data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

df = df.apply(
    lambda col: col.map(
        lambda x: int(x.decode("utf-8"))
        if isinstance(x, bytes) else int(x)
    )
)

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]
threshold = saved_data["threshold"]

X = df[features]
y = df["Result"]

# Recreate the same training/validation/test split
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Predict using the saved model and selected threshold
phishing_index = list(model.classes_).index(-1)

probabilities = model.predict_proba(X_test)[:, phishing_index]

predictions = [-1 if p >= threshold else 1 for p in probabilities]

# Calculate metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, pos_label=-1)
recall = recall_score(y_test, predictions, pos_label=-1)
f1 = f1_score(y_test, predictions, pos_label=-1)

print("\n========== PHISHSHIELD PERFORMANCE REPORT ==========")

print("\nDataset Information")
print("Total records:", len(df))
print("URL features used:", len(features))
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Test records:", len(X_test))

print("\nModel Information")
print("Algorithm: Random Forest Classifier")
print("Number of estimators:", model.n_estimators)
print("Selected threshold:", threshold)

print("\nPerformance Metrics")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Phishing Precision:", round(precision * 100, 2), "%")
print("Phishing Recall:", round(recall * 100, 2), "%")
print("Phishing F1-Score:", round(f1 * 100, 2), "%")

print("\nClassification Report")
print(
    classification_report(
        y_test,
        predictions,
        labels=[-1, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )
)

print("\nConfusion Matrix")
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[-1, 1]
    )
)

print("\n========== REPORT COMPLETED ==========")
