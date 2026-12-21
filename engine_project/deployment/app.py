"""
Streamlit web app for the Engine Predictive-Maintenance classifier.

It loads the Random Forest model that the GitHub Actions pipeline trained and
committed into this folder, collects the six sensor readings from the operator,
assembles them into a one-row dataframe with the exact feature names the model
was trained on, and shows whether the engine needs maintenance together with the
model's probability.
"""

import os
import joblib
import pandas as pd
import streamlit as st

# load the model from the same folder as this script (works regardless of cwd)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_engine_model_v1.joblib")

# the exact feature names the model was trained on (see prep.py / train.py)
FEATURES = [
    "engine_rpm", "lub_oil_pressure", "fuel_pressure",
    "coolant_pressure", "lub_oil_temp", "coolant_temp",
]

# set_page_config must be the FIRST Streamlit command in the script
st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🛠️")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("Engine Predictive Maintenance")
st.write(
    "Predict whether an engine is likely to need maintenance from six routine "
    "sensor readings. Enter the current readings below and click **Predict**."
)

# --- collect the six sensor inputs ---
st.subheader("Sensor readings")
col1, col2 = st.columns(2)

with col1:
    engine_rpm = st.number_input("Engine RPM", min_value=0.0, max_value=3000.0, value=750.0, step=1.0)
    lub_oil_pressure = st.number_input("Lub Oil Pressure", min_value=0.0, max_value=10.0, value=2.5, step=0.01)
    fuel_pressure = st.number_input("Fuel Pressure", min_value=0.0, max_value=30.0, value=6.5, step=0.01)

with col2:
    coolant_pressure = st.number_input("Coolant Pressure", min_value=0.0, max_value=10.0, value=2.3, step=0.01)
    lub_oil_temp = st.number_input("Lub Oil Temperature", min_value=0.0, max_value=120.0, value=77.0, step=0.01)
    coolant_temp = st.number_input("Coolant Temperature", min_value=0.0, max_value=200.0, value=78.0, step=0.01)

# --- assemble a single-row dataframe with the exact training feature names ---
input_df = pd.DataFrame([{
    "engine_rpm": engine_rpm,
    "lub_oil_pressure": lub_oil_pressure,
    "fuel_pressure": fuel_pressure,
    "coolant_pressure": coolant_pressure,
    "lub_oil_temp": lub_oil_temp,
    "coolant_temp": coolant_temp,
}])[FEATURES]

st.subheader("Model input")
st.dataframe(input_df)

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    if pred == 1:
        st.error(f"⚠️ Engine needs maintenance (fault probability {proba:.2%})")
    else:
        st.success(f"✅ Engine operating normally (fault probability {proba:.2%})")
