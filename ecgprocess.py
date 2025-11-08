import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os

# Step 0: Create folders if they don't exist
os.makedirs("D:/cardiac_project/data_raw", exist_ok=True)
os.makedirs("D:/cardiac_project/data_preproc", exist_ok=True)

# Step 1: Create sample ECG CSV if missing
csv_path = "D:/cardiac_project/data_raw/sample_ecg.csv"
if not os.path.exists(csv_path):
    t = np.linspace(0, 10, 1000)
    ecg_signal = 0.5*np.sin(2*np.pi*1*t) + 0.05*np.random.randn(1000)
    pd.DataFrame({'ECG': ecg_signal}).to_csv(csv_path, index=False)
    print("sample_ecg.csv created in data_raw folder!")

# Step 2: Load ECG file
df = pd.read_csv(csv_path)
signal = df['ECG'].values[:1000]
fs = 250  # Hz

# Step 3: Bandpass filter (0.5–40 Hz)
def bandpass(signal, fs, low=0.5, high=40):
    b, a = butter(3, [low/(0.5*fs), high/(0.5*fs)], btype='band')
    return filtfilt(b, a, signal)

filtered = bandpass(signal, fs)

# Step 4: Save filtered data
output_path = "D:/cardiac_project/data_preproc/filtered_ecg.csv"
pd.DataFrame(filtered, columns=['Filtered_ECG']).to_csv(output_path, index=False)
print("Filtered ECG saved in data_preproc folder!")

# Step 5: Plot
plt.plot(signal, label="Raw ECG")
plt.plot(filtered, label="Filtered ECG")
plt.legend()
plt.show()
