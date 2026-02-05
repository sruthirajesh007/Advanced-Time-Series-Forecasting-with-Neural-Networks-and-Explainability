# Advanced-Time-Series-Forecasting-with-Neural-Networks-and-Explainability
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
#------------------------------------------
#       MULTIVARIANT TIME-SERIES DATA
#------------------------------------------

np.random.seed(42)

timesteps = 1000
time = np.arange(timesteps)

data = pd.DataFrame({
    "temp": 10 + 10*np.sin(2*np.pi*time/365) + np.random.normal(0, 0.5, timesteps),
    "humidity": 50 + 20*np.sin(2*np.pi*time/180) + np.random.normal(0, 1, timesteps),
    "wind": 5 + np.random.normal(0, 0.3, timesteps),
    "pressure": 1013 + np.random.normal(0, 0.8, timesteps),
    "energy": 100 + 0.05*time + 5*np.sin(2*np.pi*time/30) + np.random.normal(0, 2, timesteps)
})

target_col = "energy"
features = data.columns.tolist()
#------------------------------------------
#                SCALING
#------------------------------------------

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

SEQ_LEN = 30
HORIZON = 5

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_len, horizon):
        self.X, self.y = [], []
        for i in range(len(data) - seq_len - horizon):
            self.X.append(data[i:i+seq_len])
            self.y.append(data[i+seq_len:i+seq_len+horizon, -1])
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_size = int(0.8 * len(scaled_data))
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

train_ds = TimeSeriesDataset(train_data, SEQ_LEN, HORIZON)
test_ds = TimeSeriesDataset(test_data, SEQ_LEN, HORIZON)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMModel(
    input_size=len(features),
    hidden_size=64,
    num_layers=2,
    horizon=HORIZON
).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 25

for epoch in range(EPOCHS):
    model.train()
    losses = []
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        preds = model(X)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {np.mean(losses):.4f}")

model.eval()
preds, actuals = [], []

with torch.no_grad():
    for X, y in test_loader:
        X = X.to(device)
        out = model(X)
        preds.append(out.cpu().numpy())
        actuals.append(y.numpy())

preds = np.vstack(preds)
actuals = np.vstack(actuals)

mae = mean_absolute_error(actuals, preds)
rmse = np.sqrt(mean_squared_error(actuals, preds))
mape = np.mean(np.abs((actuals - preds) / actuals)) * 100

print("LSTM Performance")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape)

target_series = data[target_col]

# ARIMA
arima_model = ARIMA(target_series[:train_size], order=(2,1,2)).fit()
arima_forecast = arima_model.forecast(steps=len(target_series)-train_size)

# Exponential Smoothing
ets_model = ExponentialSmoothing(
    target_series[:train_size],
    trend="add",
    seasonal="add",
    seasonal_periods=30
).fit()

ets_forecast = ets_model.forecast(len(target_series)-train_size)

def integrated_gradients(model, input_tensor, baseline=None, steps=50):
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)

    scaled_inputs = [
        baseline + (float(i)/steps)*(input_tensor-baseline)
        for i in range(steps+1)
    ]

    grads = []
    for inp in scaled_inputs:
        inp.requires_grad = True
        output = model(inp).sum()
        model.zero_grad()
        output.backward()
        grads.append(inp.grad.detach().clone())

    avg_grads = torch.mean(torch.stack(grads), dim=0)
    integrated_grad = (input_tensor - baseline) * avg_grads
    return integrated_grad

sample_input, _ = test_ds[10]
sample_input = sample_input.unsqueeze(0).to(device)

ig = integrated_gradients(model, sample_input)
importance = ig.abs().mean(dim=1).cpu().numpy()[0]

plt.figure(figsize=(10,5))
plt.bar(features, importance)
plt.title("Feature Importance via Integrated Gradients")
plt.xticks(rotation=45)
plt.show()

