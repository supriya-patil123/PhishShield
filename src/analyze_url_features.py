
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "phishshield_url_model.pkl"

print("Loading PhishShield URL model...")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]

importance = model.feature_importances_

results = sorted(
    zip(features, importance),
    key=lambda item: item[1],
    reverse=True
)

print("\n===== FEATURE IMPORTANCE ANALYSIS =====")

for feature, score in results:
    print(f"{feature:<30} {score * 100:.2f}%")

print("\n=======================================")
print("Feature analysis completed!")
