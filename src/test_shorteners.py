from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://bit.ly/abc123",
    "https://tinyurl.com/test",
    "https://t.co/test",
    "https://rb.gy/test",
    "https://www.bit.ly/abc123"
]

for url in test_urls:
    features = extract_features(url)
    print("\nURL:", url)
    print("Shortener feature:", features["Shortining_Service"].iloc[0])