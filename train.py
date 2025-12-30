import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib 
from sklearn.preprocessing import MinMaxScaler
from model import LSTMModelDemo

# --- DATA GENERATION (Synthetic Bitcoin Data) ---
# Simulating a price around $90k with volatility
t = np.linspace(0, 50, 1000)
# Base trend + multiple sine waves for seasonality + noise
raw_data = (np.sin(t) + np.sin(0.5 * t) + np.random.normal(0, 0.1, 1000)) * 1000 + 90000 
raw_data = raw_data.reshape(-1, 1) # (1000, 1)

# --- NORMALIZATION ---
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(raw_data) # Normalize to 0-1
joblib.dump(scaler, "scaler.pkl") # Save scaler for inference

data = data_scaled.flatten() 

X = []
y = []

seq_length = 4 

for i in range(len(data) - seq_length):
    X.append(data[i:i + seq_length])
    y.append(data[i + seq_length])

X = np.array(X)
y = np.array(y)


X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)   
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)  


model = LSTMModelDemo()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


epochs = 100 # Reduced from 5000 for faster demonstration

print("Starting training...")
for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")


# ------------------------------
# Test with a sequence from the real data (unseen in specific loop logic but used for demo)
test_seq_val = data[-seq_length:] # Take last valid sequence
test_seq = torch.tensor(test_seq_val, dtype=torch.float32).reshape(1, seq_length, 1)
pred = model(test_seq)

# Inverse transform prediction
pred_real = scaler.inverse_transform(pred.detach().numpy())

# Save state_dict
torch.save(model.state_dict(), "lstm_model.pth")

print("\n Normalized Prediction:", pred.item())
print(f" Real Value Prediction: ${pred_real[0][0]:.2f}")