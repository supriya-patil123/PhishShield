# PhishShield: AI-Based Phishing URL Detector

PhishShield is a Streamlit web application that analyzes a website URL and predicts whether it may be phishing or legitimate.

## Features
- URL input and validation
- Machine learning-based URL classification
- Suspicious URL pattern warnings with explanations
- Scan history and scan statistics
- CSV export of scan history

## Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- Random Forest classifier

## Dataset
The model was trained using the UCI Phishing Websites dataset.

## How to Run
1. Open the project folder in VS Code.
2. Activate the virtual environment:
   `.\venv\Scripts\Activate.ps1`
3. Run the application:
   `py -m streamlit run app.py`
4. Open the local URL shown in the terminal.

## Important Note
PhishShield is an academic prototype. Its prediction is based on selected URL features and does not verify the website's actual safety. A legitimate prediction is not a guarantee that a website is safe.
## Dataset Attribution

This project uses the **Phishing Websites** dataset from the UCI Machine Learning Repository.

- **Original authors:** Rami Mohammad and Lee McCluskey
- **Source:** https://archive.ics.uci.edu/dataset/327/phishing
- **DOI:** https://doi.org/10.24432/C51W2X
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset is credited to its original authors and source.
