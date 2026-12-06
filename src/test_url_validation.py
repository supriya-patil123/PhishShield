
from feature_extraction import extract_features
test_urls = [
    "https://example.com",
    "example.com",
    "",
    "https://",
    "https://example.com/path",
    "https://example.com:abc",
    "https://example.com:99999",
    "https://exa mple.com",
    "ftp://example.com",
    "https:///example.com"
]


for url in test_urls:
    print("\nTesting:", repr(url))

    try:
        features = extract_features(url)
        print("Accepted")
    except ValueError as error:
        print("Rejected:", error)
