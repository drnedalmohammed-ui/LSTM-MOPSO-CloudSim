
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------- Configuration ----------------
SEED = 42
WINDOW = 20
TRAIN_END = 640
VALIDATION_END = 800
EPOCHS = 200
BATCH_SIZE = 32
HIDDEN_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 20

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(__file__).resolve().parent
INPUT = BASE / "synthetic_workload.csv"
OUTPUT = BASE / "lstm_v2_predictions.csv"
MODEL_OUTPUT = BASE / "lstm_v2_model.pt"

device = torch.device("cpu")

# ---------------- Load data ----------------
df = pd.read_csv(INPUT)
values = df["workload"].to_numpy(dtype=np.float32)

if len(values) < VALIDATION_END + 1:
    raise ValueError("Not enough workload observations.")

# Fit normalization on training period only.
train_raw = values[:TRAIN_END]
minimum = float(train_raw.min())
maximum = float(train_raw.max())
scale = maximum - minimum

if scale <= 0:
    raise ValueError("Training workload has no variation.")

normalized = (values - minimum) / scale

def make_sequences(start, end):
    X, y = [], []
    for i in range(max(start, WINDOW), end):
        X.append(normalized[i-WINDOW:i])
        y.append(normalized[i])
    return np.asarray(X), np.asarray(y)

X_train, y_train = make_sequences(WINDOW, TRAIN_END)
X_val, y_val = make_sequences(TRAIN_END, VALIDATION_END)
X_test, y_test = make_sequences(VALIDATION_END, len(values))

def to_tensors(X, y):
    X_tensor = torch.tensor(
        X, dtype=torch.float32
    ).unsqueeze(-1)
    y_tensor = torch.tensor(
        y, dtype=torch.float32
    ).unsqueeze(-1)
    return X_tensor, y_tensor

X_train_t, y_train_t = to_tensors(X_train, y_train)
X_val_t, y_val_t = to_tensors(X_val, y_val)
X_test_t, y_test_t = to_tensors(X_test, y_test)

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# ---------------- LSTM model ----------------
class LSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            batch_first=True
        )
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        last_state = sequence[:, -1, :]
        return self.output(self.dropout(last_state))

model = LSTMForecaster().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ---------------- Training with early stopping ----------------
best_val_loss = float("inf")
best_epoch = 0
best_state = None
epochs_without_improvement = 0

for epoch in range(EPOCHS):
    model.train()
    train_losses = []

    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        prediction = model(batch_X)
        loss = criterion(prediction, batch_y)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        val_prediction = model(X_val_t)
        val_loss = criterion(val_prediction, y_val_t).item()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1}: "
            f"Train Loss={np.mean(train_losses):.6f}, "
            f"Validation Loss={val_loss:.6f}"
        )

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping at epoch {epoch+1}")
        break

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)
torch.save(model.state_dict(), MODEL_OUTPUT)

# ---------------- Final test evaluation ----------------
model.eval()
with torch.no_grad():
    prediction = model(X_test_t).squeeze(-1).numpy()

predicted_original = prediction * scale + minimum
actual_original = y_test * scale + minimum

last_value_prediction = (
    X_test_t[:, -1, 0].numpy() * scale + minimum
)

def metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return mae, rmse

lstm_mae, lstm_rmse = metrics(
    actual_original, predicted_original
)
last_mae, last_rmse = metrics(
    actual_original, last_value_prediction
)

print("\nLSTM-v2 test results:")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.6f}")
print(f"MAE: {lstm_mae:.4f}")
print(f"RMSE: {lstm_rmse:.4f}")

print("\nLast-value test baseline:")
print(f"MAE: {last_mae:.4f}")
print(f"RMSE: {last_rmse:.4f}")

result = pd.DataFrame({
    "TimeIndex": np.arange(VALIDATION_END, len(values)),
    "ActualWorkload": actual_original,
    "LastValuePrediction": last_value_prediction,
    "LSTMPrediction": predicted_original
})

result.to_csv(
    OUTPUT, index=False, float_format="%.6f"
)

print("\nSaved predictions:", OUTPUT)
print("Saved model:", MODEL_OUTPUT)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))
print("Data: synthetic workload, not real cloud measurements.")
