
import pandas as pd
import numpy as np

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
    f1_score,
    roc_auc_score,
    average_precision_score
 )

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"

# Load dataset
data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)
df["Result"] = df["Result"].astype(int)

# Use the same nine features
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

# Recreate exactly the same data split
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

# Define models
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

# Validation-selected thresholds from the previous comparison
thresholds = {
    "Random Forest": 0.36,
    "Decision Tree": 0.35,
    "Logistic Regression": 0.38,
    "SVM": 0.12
}

results = []

print("\nPHISHSHIELD - TEST SET MODEL COMPARISON")
print("=" * 60)
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Test records:", len(X_test))

for name, model in models.items():
    print(f"\nEvaluating {name}...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)
    phishing_index = list(model.classes_).index(-1)
    phishing_probs = probabilities[:, phishing_index]

    threshold = thresholds[name]
    predictions = np.where(phishing_probs >= threshold, -1, 1)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label=-1, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label=-1, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label=-1, zero_division=0
    )
    
    # Calculate ROC-AUC and PR-AUC
    actual_phishing = (y_test == -1).astype(int)
    predicted_phishing = (predictions == -1).astype(int)

    roc_auc = roc_auc_score(
        actual_phishing, phishing_probs
    )

    pr_auc = average_precision_score(
        actual_phishing, phishing_probs
    )    
    
    results.append({
        "Algorithm": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Phishing Precision (%)": round(precision * 100, 2),
        "Phishing Recall (%)": round(recall * 100, 2),
        "F1 Score (%)": round(f1 * 100, 2),
        "ROC-AUC (%)": round(roc_auc * 100, 2),
        "PR-AUC (%)": round(pr_auc * 100, 2)
    })
   

# Display final comparison
results_df = pd.DataFrame(results)

print("\nFINAL TEST SET COMPARISON")
print("=" * 80)
print(results_df.to_string(index=False))

# Save report
output_path = BASE_DIR / "models" / "model_comparison_results.csv"
results_df.to_csv(output_path, index=False)

print("\nComparison report saved to:", output_path)
print("\nExisting PhishShield model was not changed.")
