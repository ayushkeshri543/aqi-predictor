import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="centered")

model = joblib.load("aqi_model.pkl")
scaler = joblib.load("aqi_scaler.pkl")
features = joblib.load("aqi_features.pkl")

st.title("🌫️ Air Quality Index (AQI) Predictor")
st.write("Enter pollutant levels to predict the Air Quality Index in real time.")

inputs = []
cols = st.columns(2)
for i, feat in enumerate(features):
    with cols[i % 2]:
        val = st.number_input(f"{feat}", min_value=0.0, value=10.0, step=1.0)
        inputs.append(val)

if st.button("Predict AQI"):
    X = scaler.transform(np.array(inputs).reshape(1, -1))
    prediction = model.predict(X)[0]

    st.metric("Predicted AQI", f"{prediction:.1f}")

    if prediction <= 50:
        st.success("Good air quality ✅")
    elif prediction <= 100:
        st.info("Satisfactory air quality 🙂")
    elif prediction <= 200:
        st.warning("Moderate — sensitive groups should limit exposure ⚠️")
    elif prediction <= 300:
        st.warning("Poor air quality 😷")
    else:
        st.error("Severe — avoid outdoor activity 🚨")

st.caption("Built with scikit-learn + Streamlit")
