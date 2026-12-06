import joblib
from pathlib import Path

from feature_extraction import extract_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "phishshield_url_model_v2.pkl"

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
expected_features = saved_data["features"]
threshold = saved_data["threshold"]


def predict_url(url):
    features = extract_features(url)
    features = features[expected_features]

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)

    phishing_index = classes.index(-1)
    phishing_probability = probabilities[phishing_index]

    if phishing_probability >= threshold:
        result = "Phishing"
        confidence = phishing_probability * 100
    else:
        result = "Legitimate"
        confidence = (1 - phishing_probability) * 100

    return {
        "url": url,
        "prediction": result,
        "confidence": round(confidence, 2),
        "features": features
    }