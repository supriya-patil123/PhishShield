import joblib
import pandas as pd

from pathlib import Path
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_PATH = BASE_DIR / "models" / "phishshield_url_model.pkl"

# Load dataset
raw_data, metadata = arff.loadarff(DATASET_PATH)
data = pd.DataFrame(raw_data)

# Convert byte values and columns to numeric
for column in data.columns:
    data[column] = data[column].apply(
        lambda value: value.decode("utf-8")
        if isinstance(value, bytes) else value
    )
    data[column] = pd.to_numeric(data[column])

# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]

X = data[features]
y = data["Result"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Get the model's probability for the phishing class (-1)
phishing_index = list(model.classes_).index(-1)
phishing_probabilities = model.predict_proba(X_test)[:, phishing_index]

print("\n===== PHISHSHIELD THRESHOLD COMPARISON =====")
print("Phishing is predicted when its probability is >= threshold.")
print("All results below use the same held-out test split.\n")

# Compare several decision thresholds
thresholds = [0.30, 0.40, 0.50, 0.60]

for threshold in thresholds:
    predictions = [
        -1 if probability >= threshold else 1
        for probability in phishing_probabilities
    ]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[-1, 1]
    )

    # Matrix layout:
    # [[phishing correctly detected, phishing missed],
    #  [legitimate falsely flagged, legitimate correctly identified]]
    detected_phishing = matrix[0, 0]
    missed_phishing = matrix[0, 1]
    false_alarms = matrix[1, 0]
    correctly_legitimate = matrix[1, 1]

    phishing_precision = (
        detected_phishing / (detected_phishing + false_alarms)
        if detected_phishing + false_alarms else 0
    )

    phishing_recall = (
        detected_phishing / (detected_phishing + missed_phishing)
        if detected_phishing + missed_phishing else 0
    )

    accuracy = accuracy_score(y_test, predictions)

    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Phishing precision: {phishing_precision * 100:.2f}%")
    print(f"Phishing recall: {phishing_recall * 100:.2f}%")
    print(f"Phishing URLs missed: {missed_phishing}")
    print(f"Legitimate URLs falsely flagged: {false_alarms}")
    print("-" * 45)

print("\n=============================================")