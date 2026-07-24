import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Page Config
st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

st.title("Diabetes Disease Progression Predictor")
st.write("This app predicts the quantitative measure of disease progression one year after baseline.")

# Cache the model training so it only runs once per session
@st.cache_resource
def train_model():
    # Load dataset
    diabetes = load_diabetes()
    X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    y = diabetes.target
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    return model, scaler, diabetes.feature_names

# Get model and scaler
try:
    model, scaler, feature_names = train_model()
except Exception as e:
    st.error("Error training the model. Please check dependencies.")
    st.stop()

st.sidebar.header("Patient Data Input")

# Create input sliders for the 10 baseline variables in the diabetes dataset
age = st.sidebar.slider("Age (scaled)", min_value=-0.2, max_value=0.2, value=0.0)
sex = st.sidebar.selectbox("Sex", options=["Male (0.05)", "Female (-0.04)"])
bmi = st.sidebar.slider("Body Mass Index (BMI)", min_value=-0.2, max_value=0.2, value=0.0)
bp = st.sidebar.slider("Average Blood Pressure (BP)", min_value=-0.2, max_value=0.2, value=0.0)
s1 = st.sidebar.slider("T-Cells (s1)", min_value=-0.2, max_value=0.2, value=0.0)
s2 = st.sidebar.slider("Low-Density Lipoproteins (s2)", min_value=-0.2, max_value=0.2, value=0.0)
s3 = st.sidebar.slider("High-Density Lipoproteins (s3)", min_value=-0.2, max_value=0.2, value=0.0)
s4 = st.sidebar.slider("Thyroid Stimulating Hormone (s4)", min_value=-0.2, max_value=0.2, value=0.0)
s5 = st.sidebar.slider("Lamotrigine (s5)", min_value=-0.2, max_value=0.2, value=0.0)
s6 = st.sidebar.slider("Blood Sugar Level (s6)", min_value=-0.2, max_value=0.2, value=0.0)

# Process categorical 'sex' variable
sex_val = 0.05068012 if "Male" in sex else -0.04464164

# Predict Button
if st.button("Predict Progression"):
    # Construct DataFrame
    input_data = pd.DataFrame([[age, sex_val, bmi, bp, s1, s2, s3, s4, s5, s6]], columns=feature_names)
    
    # Scale and predict
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    
    st.success(f"Predicted Disease Progression Score: **{prediction[0]:.2f}**")
    st.info("Note: The score is a quantitative measure of disease progression one year after baseline (ranges from ~25 to ~346).")
