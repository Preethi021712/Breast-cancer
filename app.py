import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🏥",
    layout="wide"
)

st.title("Breast Cancer Prediction System")
st.write("Machine Learning Prediction Using Support Vector Machine (SVM)")

st.warning(
    "Educational project only. This application is not a medical "
    "diagnostic tool and must not be used for healthcare decisions."
)

# --------------------------------
# LOAD MODEL AND SCALER
# --------------------------------

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, scaler

model, scaler = load_model()

# --------------------------------
# LOAD DATASET
# --------------------------------

df = pd.read_csv("brca.csv")

X = df.drop("y", axis=1)
y = df["y"]

# --------------------------------
# PATIENT INPUT SECTION
# --------------------------------

st.header("Enter Patient Measurements")

st.write("Enter the 30 numerical features below.")

input_values = {}

with st.form("prediction_form"):

    st.subheader("Mean Features")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns[:10]):
        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                min_value=float(X[feature].min()),
                max_value=float(X[feature].max()),
                value=float(X[feature].median()),
                format="%.5f"
            )

    st.subheader("Error Features")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns[10:20]):
        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                min_value=float(X[feature].min()),
                max_value=float(X[feature].max()),
                value=float(X[feature].median()),
                format="%.5f"
            )

    st.subheader("Worst Features")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(X.columns[20:30]):
        with col1 if i % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature,
                min_value=float(X[feature].min()),
                max_value=float(X[feature].max()),
                value=float(X[feature].median()),
                format="%.5f"
            )

    submitted = st.form_submit_button("Predict")

# --------------------------------
# PREDICTION
# --------------------------------

if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=X.columns
    )

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    st.subheader("Prediction Result")

    if prediction == "B":
        st.success("Predicted Class: B (Benign)")
    elif prediction == "M":
        st.error("Predicted Class: M (Malignant)")
    else:
        st.info(f"Predicted Class: {prediction}")

    st.caption(
        "This is an educational model output, not a diagnosis."
    )

# --------------------------------
# MODEL EVALUATION DASHBOARD
# --------------------------------

st.divider()

st.header("Model Evaluation Dashboard")

# Same train-test split used during model training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Apply saved scaler
X_test_scaled = scaler.transform(X_test)

# Generate predictions
y_pred = model.predict(X_test_scaled)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="M",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="M",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="M",
    zero_division=0
)

# Display performance metrics
st.subheader("Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")

# --------------------------------
# CONFUSION MATRIX
# --------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["B", "M"]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Benign", "Actual Malignant"],
    columns=["Predicted Benign", "Predicted Malignant"]
)

st.dataframe(cm_df, use_container_width=True)

# --------------------------------
# CLASSIFICATION REPORT
# --------------------------------

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    labels=["B", "M"],
    target_names=["Benign", "Malignant"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df, use_container_width=True)

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.write(
    "**Algorithm Used:** Support Vector Machine (SVM)"
)

st.write(
    "**Kernel:** Radial Basis Function (RBF)"
)

st.caption(
    "Developed as an educational machine learning project."
)