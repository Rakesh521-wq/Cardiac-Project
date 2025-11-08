import tkinter as tk
from tkinter import messagebox
import matplotlib
matplotlib.use('TkAgg')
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

# Create CSV if not exists
if not os.path.exists(CSV_LOG_PATH):
    df_init = pd.DataFrame(columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                           ['HeartRate', 'Prediction', 'AdaptiveThreshold', 'PatientID'])
    df_init.to_csv(CSV_LOG_PATH, index=False)
    print(f"✅ Created log file at {CSV_LOG_PATH}")

# -----------------------------
# GUI SETUP
# -----------------------------
root = tk.Tk()
root.title("Adaptive ECG Monitoring Dashboard")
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
    """Calculate heart rate from ECG signal using NeuroKit2"""
    peaks_df = nk.ecg_findpeaks(ecg_signal, sampling_rate=sampling_rate)
    peak_indices = np.where(peaks_df['ECG_R_Peaks'])[0]
    rr_intervals = np.diff(peak_indices) / sampling_rate * 1000  # ms
    if len(rr_intervals) == 0:
        return 70
    bpm = 60000 / np.mean(rr_intervals)
    return int(bpm)

def get_adaptive_threshold(patient_id):
    """Compute patient-specific adaptive threshold"""
    if not os.path.exists(CSV_LOG_PATH):
        return 1.0
    try:
        df = pd.read_csv(CSV_LOG_PATH, error_bad_lines=False, warn_bad_lines=True)
    except Exception as e:
        print("Error reading CSV:", e)
        return 1.0
    df_patient = df[df['PatientID'] == patient_id]
    if len(df_patient) == 0:
        return 1.0
    ecg_cols = [f'ECG{i}' for i in range(SEQUENCE_LENGTH)]
    df_patient = df_patient[ecg_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    last_ecgs = df_patient.tail(50).values
    peaks = last_ecgs.max(axis=1)
    threshold = peaks.mean() + 2 * peaks.std()
    return threshold

def log_ecg_data(new_ecg, heart_rate, prediction, adaptive_threshold, patient_id=PATIENT_ID):
    """Log ECG sequence and metadata to CSV"""
    timestamp = datetime.datetime.now()
    row = [timestamp] + list(new_ecg) + [heart_rate, prediction, adaptive_threshold, patient_id]
    df_row = pd.DataFrame([row], columns=['Timestamp'] + [f'ECG{i}' for i in range(SEQUENCE_LENGTH)] +
                                       ['HeartRate', 'Prediction', 'AdaptiveThreshold', 'PatientID'])
    df_row.to_csv(CSV_LOG_PATH, mode='a', header=False, index=False)
    print(f"✅ ECG logged at {timestamp}")

def update_ecg():
    """Simulate new ECG, update plot, compute heart rate and adaptive threshold"""
    # 1️⃣ Simulate ECG
    new_ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:SEQUENCE_LENGTH]

    # 2️⃣ Heart rate
    heart_rate = calculate_heart_rate(new_ecg)

    # 3️⃣ Adaptive threshold
    adaptive_threshold = get_adaptive_threshold(PATIENT_ID)

    # 4️⃣ Prediction
    new_peak = new_ecg.max()
    prediction = 1 if new_peak > adaptive_threshold else 0

    # 5️⃣ Plot ECG
    ax.clear()
    ax.plot(new_ecg, color='blue')
    ax.set_title("ECG Signal")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.5, 1.5)
    canvas.draw()

    # 6️⃣ Update status
    if prediction == 0:
        status_label.config(text=f"Status: Normal ECG ✅  HR: {heart_rate} bpm", fg="green")
    else:
        status_label.config(text=f"Status: Anomalous ECG ⚠️  HR: {heart_rate} bpm", fg="red")
        # Optional alert
        # messagebox.showwarning("ECG Alert", "Anomalous ECG detected!")

    # 7️⃣ Log data
    log_ecg_data(new_ecg, heart_rate, prediction, adaptive_threshold, PATIENT_ID)

    # 8️⃣ Schedule next update (2 sec)
    root.after(2000, update_ecg)

# -----------------------------
# START GUI UPDATES
# -----------------------------
update_ecg()  # start immediately
root.mainloop()
