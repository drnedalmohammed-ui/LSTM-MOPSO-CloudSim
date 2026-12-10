
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge
import joblib

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "synthetic_workload.csv")
values = df["workload"].to_numpy(dtype=float)

split = int(len(values) * 0.8)
window = 20

# Fit normalization using training data only.
train_values = values[:split]
minimum = train_values.min()
maximum = train_values.max()
scale = maximum - minimum

if scale <= 0:
    raise ValueError("Training workload has no variation.")

normalized = (values - minimum) / scale

def sequences(start, end):
    X, y = [], []
    for i in range(max(start, window), end):
        X.append(normalized[i-window:i])
        y.append(normalized[i])
    return np.asarray(X), np.asarray(y)

X_train, y_train = sequences(window, split)
X_test, y_test = sequences(split, len(values))

last_value_prediction = X_test[:, -1]

model = Ridge(alpha=1.0)
model.fit(X_train, y_train)
ridge_prediction = model.predict(X_test)

def report(name, prediction):
    prediction_original = prediction * scale + minimum
    actual_original = y_test * scale + minimum
    mae = mean_absolute_error(actual_original, prediction_original)
    rmse = np.sqrt(mean_squared_error(actual_original, prediction_original))
    print(f"{name}: MAE={mae:.4f}, RMSE={rmse:.4f}")

report("Last-value baseline", last_value_prediction)
report("Ridge regression", ridge_prediction)

model_path = BASE / "ridge_forecaster.joblib"
joblib.dump(model, model_path)

# Export chronological test predictions for Java integration.
predicted_original = ridge_prediction * scale + minimum
actual_original = y_test * scale + minimum

output = pd.DataFrame({
    "TimeIndex": np.arange(split, len(values)),
    "ActualWorkload": actual_original,
    "LastValuePrediction": last_value_prediction * scale + minimum,
    "RidgePrediction": predicted_original
})

# Workload values are clipped to the observed training range for safe
# scheduling inputs; raw predictions remain available in the model output.
output["RidgePredictionClipped"] = np.clip(
    output["RidgePrediction"], minimum, maximum
)

csv_path = BASE / "forecast_predictions.csv"
output.to_csv(csv_path, index=False, float_format="%.6f")

print("Saved model:", model_path)
print("Saved predictions:", csv_path)
print("Prediction rows:", len(output))
print("Evaluation uses synthetic test data only.")
print(f"Training normalization range: {minimum:.6f} to {maximum:.6f}")
