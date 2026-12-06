from feature_extraction import extract_features

test_urls = [
    "https://abc.com",
    "https://example.com/" + "a" * 40,
    "https://example.com/" + "a" * 70
]

for url in test_urls:
    features = extract_features(url)

    print("\nURL length:", len(url))
    print("URL_Length feature:", features["URL_Length"].iloc[0])