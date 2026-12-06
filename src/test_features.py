
from feature_extraction import extract_features

test_urls = [
    "https://www.google.com",
    "https://my-bank.com",
    "https://bit.ly/abc123",
    "http://192.168.1.1/login",
    "https://example.com/login-page"
]

for url in test_urls:
    print("\n" + "=" * 55)
    print("URL:", url)

    features = extract_features(url)

    print(features.to_string(index=False))
