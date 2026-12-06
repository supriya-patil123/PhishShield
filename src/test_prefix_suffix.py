
from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "https://my-bank.com",
    "https://secure-login.example.com",
    "https://example.com/login-page"
]

for url in test_urls:
    features = extract_features(url)

    print("\nURL:", url)
    print(
        "Prefix-Suffix:",
        features["Prefix_Suffix"].iloc[0]
    )
