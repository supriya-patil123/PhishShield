from feature_extraction import extract_features

test_urls = [
    "https://example.com",
    "http://192.168.1.1/login",
    "https://8.8.8.8"
]

for url in test_urls:
    features = extract_features(url)
    print("\nURL:", url)
    print("IP-address feature:", features["having_IP_Address"].iloc[0])