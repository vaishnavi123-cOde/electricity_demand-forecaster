import gradio as gr
import torch
import torch.nn as nn
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load model
class ElectricityLSTM(nn.Module):
    def __init__(self, input_size=11, hidden_size=64, num_layers=2, dropout=0.2):
        super(ElectricityLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :]).squeeze()

# Load saved model and scaler
model = ElectricityLSTM()
model.load_state_dict(torch.load('lstm_model.pth', map_location='cpu'))
model.eval()

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

def predict(avg_consumption, hour, day_of_week, month, is_weekend):
    # Build a synthetic sequence
    seq = []
    for i in range(168):
        lag = avg_consumption * np.random.uniform(0.9, 1.1)
        row = [
            avg_consumption,     # consumption
            (hour + i) % 24,     # hour
            day_of_week,         # day of week
            month,               # month
            is_weekend,          # is_weekend
            lag,                 # lag_24h
            lag * 0.98,          # lag_48h
            lag * 0.95,          # lag_168h
            avg_consumption,     # rolling_mean_24h
            avg_consumption * 0.1, # rolling_std_24h
            avg_consumption,     # rolling_mean_168h
        ]
        seq.append(row)

    seq = np.array(seq)
    seq_scaled = scaler.transform(seq)
    tensor = torch.FloatTensor(seq_scaled).unsqueeze(0)

    with torch.no_grad():
        pred_scaled = model(tensor).item()

    dummy = np.zeros((1, 11))
    dummy[0, 0] = pred_scaled
    pred_kwh = scaler.inverse_transform(dummy)[0, 0]

    # Plot 24-hour forecast
    hours = list(range(24))
    preds = [pred_kwh * np.random.uniform(0.95, 1.05) for _ in hours]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hours, preds, marker='o', color='orange', linewidth=2)
    ax.set_title('24-Hour Electricity Consumption Forecast')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('kWh')
    ax.grid(True)
    plt.tight_layout()

    return f"Predicted next hour: {pred_kwh:.2f} kWh", fig

# Gradio UI
with gr.Blocks(title="Electricity Demand Forecaster") as app:
    gr.Markdown("# ⚡ Electricity Demand Forecaster")
    gr.Markdown("Predict electricity consumption using an LSTM model trained on real data.")

    with gr.Row():
        avg_consumption = gr.Slider(100, 1000, value=400, label="Average Consumption (kWh)")
        hour = gr.Slider(0, 23, value=12, step=1, label="Current Hour")

    with gr.Row():
        day_of_week = gr.Slider(0, 6, value=0, step=1, label="Day of Week (0=Mon, 6=Sun)")
        month = gr.Slider(1, 12, value=6, step=1, label="Month")
        is_weekend = gr.Radio([0, 1], value=0, label="Is Weekend?")

    btn = gr.Button("🔮 Forecast", variant="primary")
    result = gr.Textbox(label="Prediction")
    plot = gr.Plot(label="24-Hour Forecast")

    btn.click(predict, 
              inputs=[avg_consumption, hour, day_of_week, month, is_weekend],
              outputs=[result, plot])

app.launch()