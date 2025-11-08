import neurokit2 as nk
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load trained model
# -----------------------------
model_path = "D:/cardiac_project/ecg_model.pkl"
model = joblib.load(model_path)
print("✅ Loaded trained model.")

# -----------------------------
# Generate a new ECG sequence (simulate real-time)
# -----------------------------
sequence_length = 500
new_ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:sequence_length]

# Optionally introduce an anomaly for testing
# new_ecg[100:105] += 1.2  # uncomment to test anomaly

# Convert to DataFrame with same columns as training
df_new = pd.DataFrame([new_ecg], columns=[f"ECG{i}" for i in range(sequence_length)])

# -----------------------------
# Predict using trained model
# -----------------------------
prediction = model.predict(df_new)[0]
probability = model.predict_proba(df_new)[0]

# -----------------------------
# Display result
# -----------------------------
if prediction == 0:
    print("✅ Prediction: Normal ECG")
else:
    print("⚠️ Prediction: Anomalous ECG detected!")

print(f"Prediction probabilities: {probability}")
