
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"

# Load dataset
data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

# Convert target labels
df["Result"] = df["Result"].astype(int)

# Features used by PhishShield
features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "port",
    "HTTPS_token"
]

X = df[features]
y = df["Result"]

# Split: 60% training, 20% validation, 20% testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Define algorithms
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="linear",
            probability=True,
            class_weight="balanced",
            random_state=42
        ))
    ])
}

results = []

print("\nPHISHSHIELD - MODEL COMPARISON")
print("=" * 55)

# Train and compare models using validation data
for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)
    classes = list(model.classes_)
    phishing_index = classes.index(-1)
    phishing_probs = probabilities[:, phishing_index]

    best_threshold = 0.50
    best_precision = -1
    best_recall = 0

    # Select threshold using validation data only
    for threshold in np.arange(0.05, 0.96, 0.01):
        predictions = np.where(phishing_probs >= threshold, -1, 1)

        precision = precision_score(
            y_val, predictions, pos_label=-1, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, pos_label=-1, zero_division=0
        )

        if recall >= 0.90 and precision > best_precision:
            best_precision = precision
            best_recall = recall
            best_threshold = threshold

    results.append({
        "Model": name,
        "Validation Precision": best_precision * 100,
        "Validation Recall": best_recall * 100,
        "Selected Threshold": best_threshold
    })

# Display validation comparison
results_df = pd.DataFrame(results)

print("\nVALIDATION RESULTS")
print(results_df.round(2).to_string(index=False))

# Select the model with highest validation precision
best_model_name = results_df.sort_values(
    "Validation Precision", ascending=False
).iloc[0]["Model"]

print("\nBest model based on validation precision:", best_model_name)

print("\nNote: The test set has not been used to select the model.")
print("The current PhishShield model has not been changed.")
