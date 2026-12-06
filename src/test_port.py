
from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://example.com:443",
    "http://example.com:8080"
]

for url in test_urls:
    features = extract_features(url)

    print("\nURL:", url)
    print("Port:", features["port"].iloc[0])
