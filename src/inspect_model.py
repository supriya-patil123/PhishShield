
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "phishshield_model.pkl"

print("Loading PhishShield model...")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]

print("\nMODEL INFORMATION")
print("-----------------")
print("Model type:", type(model).__name__)
print("Number of features:", len(features))

print("\nFEATURE IMPORTANCE")
print("------------------")

importance = model.feature_importances_

ranked_features = sorted(
    zip(features, importance),
    key=lambda x: x[1],
    reverse=True
)

for name, score in ranked_features:
    print(f"{name:35s} {score:.4f}")

print("\nModel inspection completed!")
