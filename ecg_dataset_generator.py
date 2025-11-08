import neurokit2 as nk
import pandas as pd
import numpy as np

# Number of sequences
n_normal = 5
n_anomaly = 5
sequence_length = 500  # number of points per ECG sequence

all_data = []

# --- Normal sequences (Label = 0) ---
for i in range(n_normal):
    ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:sequence_length]
    all_data.append([*ecg, 0])

# --- Anomaly sequences (Label = 1) ---
for i in range(n_anomaly):
    ecg = nk.ecg_simulate(duration=10, heart_rate=70, sampling_rate=50)[:sequence_length]
    # Add spikes
    ecg[50:55] += np.random.uniform(0.5, 1.5)
    ecg[200:205] -= np.random.uniform(0.5, 1.0)
    all_data.append([*ecg, 1])

# Create column names
columns = [f'ECG{i}' for i in range(sequence_length)] + ['Label']

# Save to CSV
df = pd.DataFrame(all_data, columns=columns)
df.to_csv("D:/cardiac_project/ecg_dataset.csv", index=False)
print("✅ ECG dataset with labels saved successfully!")
