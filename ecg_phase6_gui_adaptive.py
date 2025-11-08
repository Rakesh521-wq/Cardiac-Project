import tkinter as tk
from tkinter import messagebox
import matplotlib
matplotlib.use('TkAgg')  # ensure Tkinter backend
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
import datetime
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
CSV_LOG_PATH = "D:/cardiac_project/ecg_log.csv"
SEQUENCE_LENGTH = 500
PATIENT_ID = "Patient01"

# Create CSV if it does not exist
if not os.path.exists(CSV_LOG_PATH):
    df_init = pd.DataFrame(columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                           ['HeartRate', 'Prediction', 'AdaptiveThreshold', 'PatientID'])
    df_init.to_csv(CSV_LOG_PATH, index=False)
    print(f"✅ Created log file at {CSV_LOG_PATH}")

# -----------------------------
# GUI SETUP
# -----------------------------
root = tk.Tk()
root.title("Adaptive ECG Monitoring Dashboard - Phase 6")
root.geometry("900x500")

# Matplotlib Figure
fig, ax = plt.subplots(figsize=(9,3))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack()

# Status Label
status_label = tk.Label(root, text="Status: Waiting", font=("Arial", 14))
status_label.pack()

# -----------------------------
# FUNCTIONS
# -----------------------------
def calculate_heart_rate(ecg_signal, sampling_rate=50):
    peaks, _ = nk.ecg_findpeaks(ecg_signal, sampling_rate=sampling_rate)
    rr_intervals = np.diff(peaks) / sampling_rate * 1000  # ms
    if len(rr_intervals) == 0:
        return 70
    bpm = 60000 / np.mean(rr_intervals)
    return int(bpm)

def get_adaptive_threshold(patient_id):
    if not os.path.exists(CSV_LOG_PATH):
        return 1.0  # default if no historical data
    df = pd.read_csv(CSV_LOG_PATH)
    df_patient = df[df['PatientID'] == patient_id]
    if len(df_patient) == 0:
        return 1.0  # default threshold
    ecg_cols = [f'ECG{i}' for i in range(SEQUENCE_LENGTH)]
    last_ecgs = df_patient.tail(50)[ecg_cols].values  # last 50 sequences
    peaks = last_ecgs.max(axis=1)
    threshold = peaks.mean() + 2 * peaks.std()
    return threshold

def update_ecg():
    # 1️⃣ Simulate new ECG
    new_ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:SEQUENCE_LENGTH]

    # 2️⃣ Calculate heart rate
    heart_rate = calculate_heart_rate(new_ecg)

    # 3️⃣ Get adaptive threshold
    adaptive_threshold = get_adaptive_threshold(PATIENT_ID)

    # 4️⃣ Predict anomaly
    new_peak = new_ecg.max()
    if new_peak > adaptive_threshold:
        prediction = 1  # anomaly
    else:
        prediction = 0  # normal

    # 5️⃣ Plot ECG
    ax.clear()
    ax.plot(new_ecg, color='blue')
    ax.set_title("ECG Signal")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.5, 1.5)
    canvas.draw()

    # 6️⃣ Update status label
    if prediction == 0:
        status_label.config(text=f"Status: Normal ECG ✅  HR: {heart_rate} bpm", fg="green")
    else:
        status_label.config(text=f"Status: Anomalous ECG ⚠️  HR: {heart_rate} bpm", fg="red")
        # Optional alert
        # messagebox.showwarning("ECG Alert", "Anomalous ECG detected!")

    # 7️⃣ Log data to CSV
    timestamp = datetime.datetime.now()
    row = [timestamp] + list(new_ecg) + [heart_rate, prediction, adaptive_threshold, PATIENT_ID]
    df_log = pd.DataFrame([row], columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                           ['HeartRate', 'Prediction', 'AdaptiveThreshold', 'PatientID'])
    df_log.to_csv(CSV_LOG_PATH, mode='a', header=False, index=False)

    # 8️⃣ Schedule next update
    root.after(2000, update_ecg)

# -----------------------------
# START LIVE UPDATES IMMEDIATELY
# -----------------------------
update_ecg()  # first ECG immediately

# -----------------------------
# RUN GUI
# -----------------------------
root.mainloop()
