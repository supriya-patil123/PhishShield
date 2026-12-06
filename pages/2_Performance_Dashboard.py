
import streamlit as st
import pandas as pd
import joblib
import sys

from pathlib import Path
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"
MODEL_PATH = BASE_DIR / "models" / "phishshield_url_model_v2.pkl"

st.set_page_config(
    page_title="PhishShield Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 PhishShield Performance Dashboard")
st.write("Model evaluation and dataset analysis")

@st.cache_data
def load_dataset():
    data, metadata = arff.loadarff(DATASET_PATH)
    df = pd.DataFrame(data)

    df = df.apply(
        lambda col: col.map(
            lambda x: int(x.decode("utf-8"))
            if isinstance(x, bytes) else int(x)
        )
    )
    return df

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    df = load_dataset()
    saved_data = load_model()

    model = saved_data["model"]
    features = saved_data["features"]
    threshold = saved_data["threshold"]

    X = df[features]
    y = df["Result"]

    # Recreate the original test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Predict using saved model
    phishing_index = list(model.classes_).index(-1)
    probabilities = model.predict_proba(X_test)[:, phishing_index]

    predictions = [
        -1 if p >= threshold else 1
        for p in probabilities
    ]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label=-1)
    recall = recall_score(y_test, predictions, pos_label=-1)
    f1 = f1_score(y_test, predictions, pos_label=-1)

    # Dataset overview
    st.subheader("📁 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("URL Features Used", len(features))
    col3.metric("Test Records", f"{len(X_test):,}")

    st.divider()

    # Model performance
    st.subheader("🎯 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1-Score", f"{f1 * 100:.2f}%")

    st.caption(
        "Precision, recall and F1-score are calculated for the phishing class."
    )

    st.divider()

    # Confusion matrix
    st.subheader("📌 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[-1, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Phishing", "Actual Legitimate"],
        columns=["Predicted Phishing", "Predicted Legitimate"]
    )

    st.dataframe(cm_df, use_container_width=True)

    st.write("**Interpretation:**")
    st.write(f"- Correctly detected phishing URLs: {cm[0][0]}")
    st.write(f"- Missed phishing URLs: {cm[0][1]}")
    st.write(f"- Legitimate URLs incorrectly flagged: {cm[1][0]}")
    st.write(f"- Correctly identified legitimate URLs: {cm[1][1]}")


    # Visual performance analysis
    st.divider()
    st.subheader("📈 Visual Performance Analysis")

    # Performance metrics chart
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
        "Score": [
            accuracy * 100,
            precision * 100,
            recall * 100,
            f1 * 100
        ]
    })

    st.markdown("#### Model Performance Metrics")
    st.bar_chart(
        metrics_df.set_index("Metric"),
        y="Score",
        y_label="Percentage (%)"
    )

    # Confusion matrix heatmap
    st.markdown("#### Confusion Matrix Heatmap")

    st.write(
        "Rows represent actual classes and columns represent predicted classes."
    )

    st.dataframe(
        cm_df.style.background_gradient(
            cmap="Blues"
        ).format("{:.0f}"),
        use_container_width=True
    )


    st.divider()

    # Model details
    st.subheader("🤖 Model Information")

    st.write("**Algorithm:** Random Forest Classifier")
    st.write(f"**Number of estimators:** {model.n_estimators}")
    st.write(f"**Classification threshold:** {threshold:.2f}")
    st.write("**Analysis type:** URL-based feature analysis")

    st.divider()

    st.info(
        "This dashboard evaluates the model on the held-out test dataset. "
        "Performance results do not guarantee real-world phishing detection accuracy."
    )

except Exception as error:
    st.error("Unable to load the performance dashboard.")
    st.caption(str(error))



# Model Algorithm Comparison
st.divider()
st.header("🤖 Machine Learning Algorithm Comparison")

comparison_path = BASE_DIR / "models" / "model_comparison_results.csv"

if comparison_path.exists():
    comparison_df = pd.read_csv(comparison_path)

    st.markdown(
        "Comparison of four algorithms evaluated on the same test dataset."
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Performance Comparison Chart")

    chart_df = comparison_df.set_index("Algorithm")[
        [
            "Accuracy (%)",
            "Phishing Precision (%)",
            "Phishing Recall (%)",
            "F1 Score (%)",
            "ROC-AUC (%)",
            "PR-AUC (%)"
        ]
    ]

        
    st.bar_chart(chart_df)

    st.success(
        "Random Forest was selected as the final algorithm "
        "based on its validation performance."
    )

else:
    st.warning("Model comparison report not found. Run the comparison script first.")

