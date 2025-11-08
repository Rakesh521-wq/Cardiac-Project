# ============================
# ECG Simulation & Analysis
# Phase 3a: Adaptive Simulation
# ============================

# --- Step 1: Import libraries ---
import neurokit2 as nk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Step 2: Generate baseline ECG (10 seconds at 70 BPM) ---
print("Generating baseline ECG...")
ecg = nk.ecg_simulate(duration=10, heart_rate=70)
plt.figure(figsize=(10, 4))
plt.plot(ecg, label="Baseline ECG", color="blue")
plt.title("Baseline Simulated ECG (70 BPM)")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# --- Step 3: Add variability (patient-specific change) ---
print("Simulating patient-specific ECG variation...")
heart_rate = 60 + np.random.randint(-10, 10)  # Random BPM between 50–70
ecg_dynamic = nk.ecg_simulate(duration=10, heart_rate=heart_rate)

# --- Step 4: Introduce small arrhythmia (random high/low peaks) ---
noise = np.random.normal(0, 0.1, len(ecg_dynamic))
ecg_dynamic = ecg_dynamic + noise
if np.random.rand() > 0.5:
    # Insert a sudden spike (simulating abnormal beat)
    ecg_dynamic[100:105] += 1.5

# --- Step 5: Detect R-peaks (heartbeats) ---
signals, info = nk.ecg_process(ecg_dynamic, sampling_rate=500)
r_peaks = info["ECG_R_Peaks"]

# --- Step 6: Plot filtered ECG with R-peaks ---
plt.figure(figsize=(10, 4))
plt.plot(signals["ECG_Clean"], label="Filtered ECG", color="green")
plt.scatter(r_peaks, signals["ECG_Clean"][r_peaks], color='red', label="R-peaks")
plt.title(f"Dynamic ECG (Heart Rate ≈ {heart_rate} BPM)")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.legend()
plt.show()

# --- Step 7: Save simulated ECG to CSV ---
df = pd.DataFrame({"ECG": ecg_dynamic})
df.to_csv("simulated_ecg.csv", index=False)
print("✅ ECG simulation complete! Saved as 'simulated_ecg.csv'")
