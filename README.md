# 🌫️ Air Quality Index (AQI) Predictor

A machine learning web app that predicts Air Quality Index (AQI) from pollutant concentrations (PM2.5, PM10, NO2, NOx, NH3, CO, SO2, O3).

## How it works
- Trained and compared 3 regression models (Linear Regression, Random Forest, Gradient Boosting) on cleaned pollutant data.
- Selected the best model automatically based on R² score (Gradient Boosting, R² ≈ 0.95).
- Deployed with Streamlit for real-time predictions and an AQI category (Good / Moderate / Poor / Severe).

## Tech Stack
Python, pandas, scikit-learn, Streamlit

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `data/city_day.csv` — raw dataset
- `clean_and_train.py` — data cleaning + model training script
- `app.py` — Streamlit web app
- `aqi_model.pkl`, `aqi_scaler.pkl`, `aqi_features.pkl` — trained model artifacts
