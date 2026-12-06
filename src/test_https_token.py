from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://https-example.com",
    "https://example.com/https-login"
]

for url in test_urls:
    features = extract_features(url)
    print("\nURL:", url)
    print("HTTPS token feature:", features["HTTPS_token"].iloc[0])