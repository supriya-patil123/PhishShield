from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://example.com@fake-site.com",
    "https://example.com/path"
]

for url in test_urls:
    features = extract_features(url)
    print("\nURL:", url)
    print("@ feature:", features["having_At_Symbol"].iloc[0])