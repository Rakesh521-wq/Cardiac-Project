import os
import pandas as pd

# Folder path
folder_path = "D:/cardiac_project"
file_name = "ecg_dataset.csv"  # Change this if your file name is different

# Full path
full_path = os.path.join(folder_path, file_name)

# Check if the file exists
if os.path.exists(full_path):
    print(f"✅ Found dataset: {full_path}")
    
    # Try reading the first few rows
    try:
        df = pd.read_csv(full_path)
        print("\n✅ Dataset loaded successfully!")
        print("Columns:", df.columns.tolist())
        print("\nPreview of first 5 rows:")
        print(df.head())
    except Exception as e:
        print(f"⚠️ Error reading CSV file: {e}")
else:
    print(f"❌ Dataset not found at: {full_path}")
    print("📁 Files present in folder:")
    print(os.listdir(folder_path))
