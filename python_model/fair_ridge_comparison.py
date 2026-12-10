
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = Path(__file__).resolve().parent

values = pd.read_csv(
    BASE / "synthetic_workload.csv"
)["workload"].to_numpy(dtype=float)

lstm = pd.read_csv(BASE / "lstm_v2_predictions.csv")

WINDOW = 20
TRAIN_END = 640
TEST_START = 800

minimum = values[:TRAIN_END].min()
maximum = values[:TRAIN_END].max()
scale = maximum - minimum

normalized = (values - minimum) / scale

def sequences(start, end):
    X, y = [], []
    for i in range(max(start, WINDOW), end):
        X.append(normalized[i-WINDOW:i])
        y.append(normalized[i])
    return np.asarray(X), np.asarray(y)

X_train, y_train = sequences(WINDOW, TRAIN_END)
X_test, y_test = sequences(TEST_START, len(values))

model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

ridge_prediction = model.predict(X_test) * scale + minimum
actual = y_test * scale + minimum

last_prediction = X_test[:, -1] * scale + minimum

lstm_prediction = lstm["LSTMPrediction"].to_numpy()
lstm_actual = lstm["ActualWorkload"].to_numpy()

if not np.allclose(actual, lstm_actual, atol=1e-4):
    raise ValueError("LSTM and Ridge test targets do not match.")

def report(name, prediction):
    mae = mean_absolute_error(actual, prediction)
    rmse = np.sqrt(mean_squared_error(actual, prediction))
    print(f"{name}: MAE={mae:.4f}, RMSE={rmse:.4f}")

print("Fair comparison: same training period and test period")
print("Training targets:", len(X_train))
print("Test targets:", len(X_test))
print()

report("Last-value baseline", last_prediction)
report("Ridge (same training period)", ridge_prediction)
report("LSTM-v2", lstm_prediction)

output = pd.DataFrame({
    "TimeIndex": np.arange(TEST_START, len(values)),
    "ActualWorkload": actual,
    "LastValuePrediction": last_prediction,
    "RidgePrediction": ridge_prediction,
    "LSTMPrediction": lstm_prediction
})

output.to_csv(
    BASE / "fair_forecast_comparison.csv",
    index=False,
    float_format="%.6f"
)

print("\nSaved:", BASE / "fair_forecast_comparison.csv")
