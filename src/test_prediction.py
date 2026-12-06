
from predict import predict_url

url = "https://www.google.com"

try:
    result = predict_url(url)

    print("\n===== PHISHSHIELD SCAN RESULT =====")

    print("URL:", result["url"])
    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")

    print("\nExtracted Features:")
    print(result["features"].to_string(index=False))

except Exception as e:
    print("Error:", e)
