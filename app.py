import streamlit as st
import numpy as np
import pickle

# -------------------------------
# Load model and scaler
# -------------------------------
model = pickle.load(open("best_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -------------------------------
# App Title
# -------------------------------
st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺")
st.title("🩺 Diabetes Prediction App")

st.write("Enter patient details below to predict diabetes risk.")

# -------------------------------
# User Inputs
# -------------------------------
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=200, value=120)
bp = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=30)

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("Predict"):

    # Convert input to array
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])

    # Scale input
    input_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # -------------------------------
    # Output
    # -------------------------------
    st.subheader("Result:")

    if prediction == 1:
        st.error(f"⚠️ High chance of Diabetes\n\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ Low chance of Diabetes\n\nProbability: {probability:.2f}")