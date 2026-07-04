import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Step 1: Load and clean
df = pd.read_csv("data/city_day.csv")
df = df.dropna(subset=["AQI"])
pollutant_cols = ["PM2.5", "PM10", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
for col in pollutant_cols:
    df[col] = df[col].fillna(df[col].median())
df.to_csv("data/cleaned_city_day.csv", index=False)
print("Cleaned shape:", df.shape)

# Step 2: Features
features = pollutant_cols
X = df[features]
y = df["AQI"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Step 3: Train & compare models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

best_model, best_name, best_r2 = None, None, -np.inf
for name, model in models.items():
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"{name}: MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.3f}")
    if r2 > best_r2:
        best_r2, best_model, best_name = r2, model, name

print(f"\nBest model: {best_name} (R2={best_r2:.3f})")

joblib.dump(best_model, "aqi_model.pkl")
joblib.dump(scaler, "aqi_scaler.pkl")
joblib.dump(features, "aqi_features.pkl")
print("Saved model files.")
