# ⚡ Electricity Demand Forecaster

A deep learning project that predicts hourly electricity consumption using an LSTM neural network trained on real-world energy data.

## 🔍 Problem
Power utilities need to know how much electricity to generate an hour in advance. Too little → blackouts. Too much → wasted money. This model solves that.

## 📊 Results
| Metric | Value |
|--------|-------|
| MAE | 18.92 kWh |
| RMSE | 26.43 kWh |
| MAPE | **6.24%** ← production grade |

## 🛠️ Tech Stack
- Python, PyTorch
- Scikit-learn
- Gradio (deployment)
- Trained on GPU (Google Colab)

## 📁 Dataset
UCI Electricity Load Diagrams 2011–2014
- 140,000+ hourly readings
- 370 real electricity clients
- 4 years of data (2011–2014)

## 🚀 Live Demo
👉 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/Vaishnavi260206/electricity-demand-forecaster)

## 🏗️ Project Structure
```
electricity_forecasting/
├── app.py              # Gradio web app
├── lstm_model.pth      # Trained LSTM model
├── scaler.pkl          # Feature scaler
└── requirements.txt    # Dependencies
```

## ⚙️ Run Locally
```bash
git clone https://github.com/YOUR_USERNAME/electricity-demand-forecaster
cd electricity-demand-forecaster
pip install -r requirements.txt
python app.py
```

## 💡 How It Works
1. 4 years of electricity data loaded and resampled to hourly intervals
2. Feature engineering — lag features, rolling stats, time features
3. LSTM trained on sequences of 168 hours (1 week) to predict the next hour
4. Gradio app wraps the model for live predictions
