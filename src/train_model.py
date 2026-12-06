
import pandas as pd
import joblib
from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset and model paths
DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
print("Loading dataset...")

data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

# Convert byte strings into integers
df = df.apply(
    lambda col: col.map(
        lambda x: int(x.decode("utf-8"))
        if isinstance(x, bytes) else int(x)
    )
)

# Separate features and target
X = df.drop("Result", axis=1)
y = df["Result"]

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Total features:", X.shape[1])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train the model
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

print("Training completed!")

# Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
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

# Save the trained model
model_path = MODEL_DIR / "phishshield_model.pkl"

joblib.dump(
    {
        "model": model,
        "features": list(X.columns)
    },
    model_path
)

print("\nModel saved successfully!")
print("Location:", model_path)

print("\nPhishShield training finished!")
