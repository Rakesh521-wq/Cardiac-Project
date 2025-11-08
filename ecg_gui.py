import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import neurokit2 as nk
import numpy as np
import pandas as pd
import joblib

# -----------------------------
# Load trained ML model
# -----------------------------
model = joblib.load("D:/cardiac_project/ecg_model.pkl")

# -----------------------------
# GUI Setup
# -----------------------------
root = tk.Tk()
root.title("Adaptive ECG Monitoring Dashboard")
root.geometry("800x500")

# Matplotlib Figure
fig, ax = plt.subplots(figsize=(8,3))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack()

# Labels
status_label = tk.Label(root, text="Status: Waiting", font=("Arial", 14))
status_label.pack()

# -----------------------------
# Function to update ECG and prediction
# -----------------------------
def update_ecg():
    # Simulate new ECG
    sequence_length = 500
    new_ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:sequence_length]

    # Optionally add anomaly for testing
    # new_ecg[100:105] += 1.2

    # Predict
    df_new = pd.DataFrame([new_ecg], columns=[f"ECG{i}" for i in range(sequence_length)])
    prediction = model.predict(df_new)[0]

    # Update plot
    ax.clear()
    ax.plot(new_ecg, color='blue')
    ax.set_title("ECG Signal")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")
    canvas.draw()

    # Update status
    if prediction == 0:
        status_label.config(text="Status: Normal ECG ✅", fg="green")
    else:
        status_label.config(text="Status: Anomalous ECG ⚠️", fg="red")
        # Optional alert popup
        # messagebox.showwarning("ECG Alert", "Anomalous ECG detected!")

    # Repeat after 2 seconds
    root.after(2000, update_ecg)

# Start updating
update_ecg()

# Run GUI
root.mainloop()
