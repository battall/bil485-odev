import gradio as gr
import os
import torch
import joblib
import numpy as np
from model import LSTMModelDemo

# Load model and scaler
model_path = os.path.join(os.path.dirname(__file__), "lstm_model.pth")
scaler_path = os.path.join(os.path.dirname(__file__), "scaler.pkl")

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}")
if not os.path.exists(scaler_path):
    raise FileNotFoundError(f"Scaler file not found at {scaler_path}")

# Load Scaler
scaler = joblib.load(scaler_path)

# Load Model
try:
    model = LSTMModelDemo()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
except Exception as e:
    print(f"Failed to load state dict: {e}, trying full model load...")
    model = torch.load(model_path, map_location='cpu')
    model.eval()

def process_input(inputs_number):
    try:
        # 1. Parse Input
        if not inputs_number or not inputs_number.strip():
            return "Error: Please enter comma-separated numbers."
        
        raw_values = [float(x.strip()) for x in inputs_number.strip().split(',')]
        if len(raw_values) != 4:
            return f"Error: Expected 4 numbers, got {len(raw_values)}."
        
        # 2. Normalize Input using the loaded scaler
        # Transform needs shape (n_samples, n_features), so (4, 1) or (1, 4)? 
        # The scaler was fitted on (N, 1). So we should transform each value individually or as a batch of 4x1?
        # The model expects a sequence of 4.
        
        raw_values_arr = np.array(raw_values).reshape(-1, 1) # (4, 1)
        normalized_values = scaler.transform(raw_values_arr) # (4, 1) scaled
        
        # 3. Create Tensor
        # Model expects (Batch=1, Seq=4, Feature=1)
        test_seq = torch.tensor(normalized_values.flatten(), dtype=torch.float32).view(1, 4, 1)
        
        # 4. Predict
        with torch.no_grad():
            pred = model(test_seq) # Output shape (1, 1)
        
        # 5. Denormalize Output
        pred_val = pred.numpy() # (1, 1)
        pred_real = scaler.inverse_transform(pred_val)
        
        return f"Predicted Bitcoin Price: ${pred_real[0][0]:,.2f}"
        
    except ValueError as e:
        return f"Error: Invalid input. Please enter numbers. {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"

# Create a Gradio interface
interface = gr.Interface(
    fn=process_input,
    inputs=gr.Textbox(lines=2, placeholder="Enter 4 past days' prices, e.g., 90000, 91500, 89000, 92000"), 
    outputs=gr.Textbox(label="Prediction"),
    title="Bitcoin Price Prediction (LSTM)",
    description="Enter the closing prices of the last 4 days to predict the next day's price. The model uses MinMax normalization internally.",
    examples=[
        ["90000, 90500, 91000, 91500"],
        ["95000, 94000, 93000, 92000"],
        ["88000, 89500, 87000, 90000"],
    ],
)

# Launch the Gradio app
if __name__ == "__main__":
    interface.launch(share=True)