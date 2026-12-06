
import streamlit as st
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse

# Project paths
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from predict import predict_url

# Page configuration
st.set_page_config(
    page_title="PhishShield",
    page_icon="🛡️",
    layout="centered"
)

# Application heading
st.title("🛡️ PhishShield")
st.subheader("AI-Powered Phishing URL Detection")

st.write(
    "Protect yourself from suspicious websites "
    "using Machine Learning."
)

st.divider()

# URL input
st.markdown("### 🔍 Scan a Website")

url = st.text_input(
    "Enter Website URL",
    placeholder="example.com"
)

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

if st.button("🔎 Scan URL", use_container_width=True):

    if not url.strip():
        st.warning("Please enter a website URL.")

    else:
        clean_url = url.strip()

        # Add HTTPS automatically if protocol is missing
        if "://" not in clean_url:
            clean_url = "https://" + clean_url

        parsed_url = urlparse(clean_url)

        if (
            parsed_url.scheme not in ("http", "https")
            or not parsed_url.netloc
            or "." not in parsed_url.netloc
        ):
            st.warning("Please enter a valid URL.")

        else:
            try:
                with st.spinner("Analysing URL..."):

                    result = predict_url(clean_url)

                    st.session_state.scan_history.append({
                        "date_time": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
                        "url": result["url"],
                        "prediction": result["prediction"]
                    })

                    st.divider()
                    st.markdown("### Scan Results")

                    st.write("**Website:**", result["url"])

                    if result["prediction"] == "Phishing":

                        st.error("⚠️ Potentially Phishing URL")

                        st.write(
                            "The model detected suspicious URL patterns. "
                            "Avoid entering personal or financial information."
                        )

                    else:
                        st.success("✅ Model classified this URL as legitimate")

                        st.write(
                            "The model classified this URL as legitimate. "
                            "This does not guarantee that the website is safe."
                        )

                    st.metric(
                        "Model Prediction Score",
                        f'{result["confidence"]:.2f}%'
                    )

                    st.caption(
                        "This is the model's predicted class probability, "
                        "not a verified measure of website safety."
                    )



                    # Suspicious feature analysis
                    st.divider()
                    st.markdown("### ⚠️ Suspicious Feature Analysis")

                    feature_descriptions = {
                        "having_IP_Address": "IP address used instead of a domain name",
                        "URL_Length": "Unusual URL length",
                        "Shortining_Service": "URL shortening service detected",
                        "having_At_Symbol": "@ symbol found in URL",
                        "double_slash_redirecting": "Additional double slash detected",
                        "Prefix_Suffix": "Hyphen found in the domain name",
                        "having_Sub_Domain": "Multiple subdomains detected",
                        "port": "Explicit port number found in URL",
                        "HTTPS_token": "HTTPS-like text found in the hostname"
                    }
                    feature_explanations = {
                        "having_IP_Address": "The URL uses an IP address instead of a domain name. This can be suspicious, but some legitimate sites use IP addresses.",
                        "URL_Length": "The URL length is unusual according to the dataset's heuristic. Long URLs can be legitimate too.",
                        "Shortining_Service": "A URL-shortening service may hide the destination website. Check the final destination before opening it.",
                        "having_At_Symbol": "The URL contains an @ symbol, which can sometimes make a misleading URL look trustworthy.",
                        "double_slash_redirecting": "An additional double slash was detected in the URL. This can be used in misleading links.",
                        "Prefix_Suffix": "The domain contains a hyphen. This alone does not mean a website is phishing.",
                        "having_Sub_Domain": "The URL has multiple subdomains. Check the actual registered domain carefully.",
                        "port": "The URL specifies a port number. This can be legitimate, but may be unusual for a public website.",
                        "HTTPS_token": "The hostname contains HTTPS-like text. Text in a hostname does not prove that the connection is secure."
                    }
            

                    suspicious_features = []

                    for feature, value in result["features"].iloc[0].items():
                        if value == -1:
                            suspicious_features.append(
                            (
                                feature_descriptions.get(feature, feature),
                                feature_explanations.get(feature, "")
                            )
                            )

                    if suspicious_features:
                        st.warning(
                            f"{len(suspicious_features)} potentially suspicious "
                            "URL pattern(s) detected."
                        )

                        for item, explanation in suspicious_features:
                            st.write("⚠️", item)
                            if explanation:
                                st.caption(explanation)

                    else:
                        st.success(
                            "No suspicious patterns were detected "
                            "among the selected URL features."
                        )
                    st.caption(
                        "These are warning indicators, not proof of phishing. "
                        "The overall prediction is made by the machine learning model."
                    )

                    # Display extracted features
                    st.divider()
                    st.markdown("### 📊 URL Feature Analysis")
                    st.dataframe(
                            result["features"].T.rename(
                                columns={0: "Extracted Value"}
                            ),
                            use_container_width=True
                    )

            except ValueError as error:
                st.warning(str(error))

            except Exception as error:
                st.error("An error occurred during URL analysis.")
                st.caption(str(error))

st.divider()

# Project information
st.markdown("### About PhishShield")

st.write(
    "PhishShield is a machine-learning-based project "
    "designed to identify potentially phishing URLs."
)

st.info(
    "Note: This initial version analyses URL characteristics "
    "only. It does not inspect webpage content, verify SSL "
    "certificates or guarantee website safety."
)

st.caption("PhishShield | Cybersecurity Project")
if st.session_state.scan_history:
    st.divider()
    st.markdown("### 🕘 Scan History")
    total_scans = len(st.session_state.scan_history)

    phishing_count = sum(
        1 for scan in st.session_state.scan_history
        if scan["prediction"] == "Phishing"
    )

    legitimate_count = sum(
        1 for scan in st.session_state.scan_history
        if scan["prediction"] == "Legitimate"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Scans", total_scans)
    col2.metric("Phishing Detected", phishing_count)
    col3.metric("Legitimate", legitimate_count)
    
    if total_scans > 0:
        chart_data = pd.DataFrame({
            "Category": ["Phishing", "Legitimate"],
            "Count": [phishing_count, legitimate_count]
        })

        st.markdown("#### 📊 Scan Distribution")

        st.bar_chart(
            chart_data.set_index("Category")
        )

        

    history_data = []

    for index, scan in enumerate(st.session_state.scan_history, start=1):
        history_data.append({
            "Scan No.": index,
            "Date & Time": scan.get("date_time", "—"),
            "Website URL": scan["url"],
            "Prediction": scan["prediction"]
        })

    st.dataframe(
        history_data,
        use_container_width=True,
        hide_index=True
    )
    csv_data = pd.DataFrame(history_data).to_csv(index=False)

    st.download_button(
        label="📥 Download Scan History",
        data=csv_data,
        file_name="PhishShield_Scan_History.csv",
        mime="text/csv",
        use_container_width=True
    )
    if st.button("🗑️ Clear Scan History"):
        st.session_state.confirm_clear_history = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning("Are you sure you want to clear the scan history?")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Yes, clear history"):
                st.session_state.scan_history = []
                st.session_state.confirm_clear_history = False
                st.rerun()

        with col2:
            if st.button("Cancel"):
                st.session_state.confirm_clear_history = False
                st.rerun()

