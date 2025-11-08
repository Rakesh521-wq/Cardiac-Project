import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# -----------------------------
# Step 0: Create folders if missing
# -----------------------------
os.makedirs("D:/cardiac_project/data_raw", exist_ok=True)
os.makedirs("D:/cardiac_project/data_preproc", exist_ok=True)

# -----------------------------
# Step 1: Create sample ECG CSV if missing
# -----------------------------
csv_path = "D:/cardiac_project/data_raw/sample_ecg.csv"
if not os.path.exists(csv_path):
    t = np.linspace(0, 10, 1000)
    ecg_signal = 0.5*np.sin(2*np.pi*1*t) + 0.05*np.random.randn(1000)  # sine + noise
    pd.DataFrame({'ECG': ecg_signal}).to_csv(csv_path, index=False)
    print("sample_ecg.csv created in data_raw folder!")

# -----------------------------
# Step 2: Load ECG file
# -----------------------------
df = pd.read_csv(csv_path)
signal = df['ECG'].values[:1000]
fs = 250  # Sampling frequency in Hz

# -----------------------------
# Step 3: Bandpass filter (0.5–40 Hz)
# -----------------------------
def bandpass(signal, fs, low=0.5, high=40):
    b, a = butter(3, [low/(0.5*fs), high/(0.5*fs)], btype='band')
    return filtfilt(b, a, signal)

filtered = bandpass(signal, fs)

# -----------------------------
# Step 4: Save filtered ECG
# -----------------------------
output_path = "D:/cardiac_project/data_preproc/filtered_ecg.csv"
pd.DataFrame(filtered, columns=['Filtered_ECG']).to_csv(output_path, index=False)
print("Filtered ECG saved in data_preproc folder!")

# -----------------------------
# Step 5: Plot Raw vs Filtered
# -----------------------------
plt.figure(figsize=(10,4))
plt.plot(signal, label="Raw ECG")
plt.plot(filtered, label="Filtered ECG")
plt.legend()
plt.title("Raw vs Filtered ECG")
plt.show()

# -----------------------------
# Step 6: Detect R-peaks (heartbeats)
# -----------------------------
peaks, _ = find_peaks(filtered, distance=fs*0.6)  # minimum 0.6 sec between peaks
print(f"Detected {len(peaks)} heartbeats")

# -----------------------------
# Step 7: Heart rate calculation
# -----------------------------
duration_sec = len(filtered)/fs
bpm = len(peaks) / duration_sec * 60
print(f"Approximate Heart Rate: {bpm:.1f} BPM")

# -----------------------------
# Step 8: Simple anomaly detection
# -----------------------------
threshold = 0.8  # adjust if needed
anomalies = peaks[filtered[peaks] > threshold]
print(f"Potential anomalies at indices: {anomalies}")

# -----------------------------
# Step 9: Plot filtered ECG with peaks
# -----------------------------
plt.figure(figsize=(10,4))
plt.plot(filtered, label="Filtered ECG")
plt.plot(peaks, filtered[peaks], "rx", label="R-peaks")
if len(anomalies) > 0:
    plt.plot(anomalies, filtered[anomalies], "ko", label="Anomalies")
plt.legend()
plt.title("Filtered ECG with Detected Peaks & Anomalies")
plt.show()
