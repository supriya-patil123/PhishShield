from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://example.com//login",
    "https://example.com/path"
]

for url in test_urls:
    features = extract_features(url)
    print("\nURL:", url)
    print("Double-slash feature:", features["double_slash_redirecting"].iloc[0])