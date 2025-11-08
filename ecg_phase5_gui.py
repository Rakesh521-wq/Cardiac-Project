import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import neurokit2 as nk
import numpy as np
import pandas as pd
import joblib
import datetime
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
CSV_LOG_PATH = "D:/cardiac_project/ecg_log.csv"
PATIENT_ID = "Patient01"
SEQUENCE_LENGTH = 500  # number of ECG points

# Create CSV if it does not exist
if not os.path.exists(CSV_LOG_PATH):
    df_init = pd.DataFrame(columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                           ['HeartRate', 'Prediction', 'Probability', 'PatientID'])
    df_init.to_csv(CSV_LOG_PATH, index=False)
    print(f"✅ Created log file at {CSV_LOG_PATH}")

# -----------------------------
# Load trained ML model
# -----------------------------
MODEL_PATH = "D:/cardiac_project/ecg_model.pkl"
model = joblib.load(MODEL_PATH)
print("✅ Loaded trained model.")

# -----------------------------
# GUI SETUP
# -----------------------------
root = tk.Tk()
root.title("Adaptive ECG Monitoring Dashboard - Phase 5")
root.geometry("900x500")

# Matplotlib Figure
fig, ax = plt.subplots(figsize=(9,3))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack()

# Status Label
status_label = tk.Label(root, text="Status: Waiting", font=("Arial", 14))
status_label.pack()

# -----------------------------
# FUNCTION TO CALCULATE HEART RATE
# -----------------------------
def calculate_heart_rate(ecg_signal, sampling_rate=50):
    peaks, _ = nk.ecg_findpeaks(ecg_signal, sampling_rate=sampling_rate)
    rr_intervals = np.diff(peaks) / sampling_rate * 1000  # in ms
    if len(rr_intervals) == 0:
        return 70  # default
    bpm = 60000 / np.mean(rr_intervals)
    return int(bpm)

# -----------------------------
# FUNCTION TO UPDATE ECG
# -----------------------------
def update_ecg():
    # 1️⃣ Simulate new ECG
    new_ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:SEQUENCE_LENGTH]

    # Optional anomaly for testing
    # new_ecg[100:105] += 1.2

    # 2️⃣ Calculate heart rate
    heart_rate = calculate_heart_rate(new_ecg)

    # 3️⃣ Predict using trained model
    df_new = pd.DataFrame([new_ecg], columns=[f"ECG{i}" for i in range(SEQUENCE_LENGTH)])
    prediction = model.predict(df_new)[0]
    probability = model.predict_proba(df_new)[0][prediction]

    # 4️⃣ Plot ECG
    ax.clear()
    ax.plot(new_ecg, color='blue')
    ax.set_title("ECG Signal")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    canvas.draw()

    # 5️⃣ Update status label
    if prediction == 0:
        status_label.config(text=f"Status: Normal ECG ✅  HR: {heart_rate} bpm", fg="green")
    else:
        status_label.config(text=f"Status: Anomalous ECG ⚠️  HR: {heart_rate} bpm", fg="red")
        # Optional alert popup
        # messagebox.showwarning("ECG Alert", "Anomalous ECG detected!")

    # 6️⃣ Log data to CSV
    timestamp = datetime.datetime.now()
    row = [timestamp] + list(new_ecg) + [heart_rate, prediction, probability, PATIENT_ID]
    df_log = pd.DataFrame([row], columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                           ['HeartRate', 'Prediction', 'Probability', 'PatientID'])
    df_log.to_csv(CSV_LOG_PATH, mode='a', header=False, index=False)

    # 7️⃣ Schedule next update (2 seconds later)
    root.after(2000, update_ecg)

# -----------------------------
# START UPDATING
# -----------------------------
root.after(1000, update_ecg)  # start after 1 second delay

# -----------------------------
# RUN GUI
# -----------------------------
root.mainloop()
