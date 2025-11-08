import pandas as pd
import numpy as np
from vedo import Plotter, Sphere, Text2D, settings, Light
import time

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------
CSV_PATH = "D:/cardiac_project/ecg_dataset.csv"  # <-- your dataset path
settings.use_depth_peeling = True
settings.default_font = "Arial"

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------
try:
    df = pd.read_csv(CSV_PATH)
    print("✅ Dataset loaded successfully from:", CSV_PATH)
    print("Columns found:", df.columns.tolist())
except Exception as e:
    print("❌ Error loading CSV file:", e)
    exit()

# Pick first numeric column
ecg_col = None
for c in df.columns:
    if df[c].dtype in [np.float64, np.int64]:
        ecg_col = c
        break

if ecg_col is None:
    print("❌ No numeric ECG column found.")
    exit()

ecg_data = df[ecg_col].values
ecg_data = (ecg_data - np.min(ecg_data)) / (np.max(ecg_data) - np.min(ecg_data))
print(f"✅ Using column '{ecg_col}' for visualization")

# -------------------------------------------------
# 3D VISUAL SETUP
# -------------------------------------------------
plotter = Plotter(title="❤️ Real-time ECG 3D Heart Visualization",
                  bg="black", size=(900, 700))
heart = Sphere(r=1.0, c="red", res=100).lighting("plastic")
txt = Text2D("Initializing 3D Heart...", pos="top-center", s=1.2, c="white")

# Add lighting and heart
light = Light(pos=(3, 3, 3), c="white", intensity=2)
plotter.add(light)
plotter.add(heart)
plotter.add(txt)

# Initial render
plotter.show(resetcam=True, zoom=1.4, interactive=False)

print("💓 Starting continuous heart animation... (Press Q to close)")

# -------------------------------------------------
# CONTINUOUS ANIMATION LOOP
# -------------------------------------------------
while True:
    for i, val in enumerate(ecg_data):
        scale = 1.0 + 0.3 * val
        color_intensity = 0.5 + 0.5 * val
        color = (1.0, color_intensity * 0.2, color_intensity * 0.2)

        heart.scale([scale, scale, scale])
        heart.color(color)
        txt.text(f"Heartbeat {i+1}/{len(ecg_data)} | ECG={val:.3f}")

        plotter.render()
        time.sleep(0.05)  # smooth visible pulse speed

    # 🔁 after finishing one ECG cycle, reset the heart
    heart.scale([1.0, 1.0, 1.0])
