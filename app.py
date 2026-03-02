import streamlit as st
import pandas as pd
import joblib

# Load model & columns
model = joblib.load("crop_yield_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("🌾 Crop Yield Prediction App")
st.write("Predict agricultural crop yield using ML")

# =======================
# Sidebar Inputs
# =======================

st.sidebar.header("Enter Crop Details")

crop = st.sidebar.selectbox(
    "Select Crop",
    ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane"]
)

season = st.sidebar.selectbox(
    "Select Season",
    ["Kharif", "Rabi", "Whole Year"]
)

state = st.sidebar.selectbox(
    "Select State",
    ["Maharashtra", "Punjab", "Karnataka", "Assam"]
)

year = st.sidebar.slider("Crop Year", 1997, 2025, 2015)

area = st.sidebar.slider("Area", 0.0, 100000.0, 1000.0)

rainfall = st.sidebar.slider("Annual Rainfall", 0.0, 4000.0, 1000.0)

fertilizer = st.sidebar.slider("Fertilizer Usage", 0.0, 10000000.0, 500000.0)

pesticide = st.sidebar.slider("Pesticide Usage", 0.0, 50000.0, 1000.0)

# =======================
# Prediction
# =======================

if st.sidebar.button("Predict Yield"):

    input_df = pd.DataFrame({
        "Crop_Year": [year],
        "Area": [area],
        "Annual_Rainfall": [rainfall],
        "Fertilizer": [fertilizer],
        "Pesticide": [pesticide],
        "Crop": [crop],
        "Season": [season],
        "State": [state]
    })

    # One-hot encode input
    input_encoded = pd.get_dummies(input_df)

    # Align with training columns
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_encoded)

    st.success(f"🌾 Predicted Yield: {prediction[0]:.2f}")