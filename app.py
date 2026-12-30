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

    
