
from urllib.parse import urlparse
import ipaddress
import pandas as pd
import re


SHORTENING_SERVICES = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rebrand.ly",
    "shorturl.at",
    "tiny.cc",
    "lnkd.in",
    "rb.gy",
    "short.io",
    "v.gd",
    "soo.gd"
}


def extract_features(url):

    url = url.strip()

    # URL validation
    if not url:
        raise ValueError("Please enter a URL.")

    # Check whether URL contains an explicit scheme
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        parsed = urlparse(url)
    else:
        url = "https://" + url
        parsed = urlparse(url)

    # Allow only HTTP and HTTPS
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("Invalid URL. Please enter a valid website address.")

    if any(char.isspace() for char in url):
        raise ValueError("URL must not contain spaces.")

    try:
        parsed.port
    except ValueError:
        raise ValueError("Invalid port in URL.")

    hostname = hostname.lower()

    # 1. IP Address
    try:
        ipaddress.ip_address(hostname)
        ip_feature = -1
    except ValueError:
        ip_feature = 1

    # 2. URL Length
    length = len(url)

    if length < 54:
        url_length = 1
    elif length <= 75:
        url_length = 0
    else:
        url_length = -1

    # 3. URL Shortening Service
    shortener_host = hostname.removeprefix("www.")

    shortener_feature = (
        -1 if shortener_host in SHORTENING_SERVICES else 1
    )

    # 4. @ Symbol
    at_feature = -1 if "@" in url else 1

    # 5. Double Slash Redirecting
    scheme_end = url.find("://") + 3
    extra_slash = url.find("//", scheme_end)

    double_slash_feature = (
        -1 if extra_slash != -1 else 1
    )

    # 6. Prefix Suffix
    prefix_suffix = -1 if "-" in hostname else 1

    # 7. Subdomain
    labels = hostname.split(".")

    if len(labels) > 3:
        subdomain_feature = -1
    elif len(labels) == 3:
        subdomain_feature = 0
    else:
        subdomain_feature = 1

    # 8. Port
    port = parsed.port

    if port is None:
        port_feature = 1
    else:
        port_feature = -1

    # 9. HTTPS Token in hostname
    https_token = (
        -1 if "https" in hostname else 1
    )

    # Store all extracted features
    features = {
        "having_IP_Address": ip_feature,
        "URL_Length": url_length,
        "Shortining_Service": shortener_feature,
        "having_At_Symbol": at_feature,
        "double_slash_redirecting": double_slash_feature,
        "Prefix_Suffix": prefix_suffix,
        "having_Sub_Domain": subdomain_feature,
        "port": port_feature,
        "HTTPS_token": https_token
    }

    return pd.DataFrame([features])
