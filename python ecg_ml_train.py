# Filename: d:/cardiac_project/ecg_ml_train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# -----------------------------
# Step 1: Load dataset
# -----------------------------
csv_path = "D:/cardiac_project/ecg_dataset.csv"
df = pd.read_csv(csv_path)
print("Columns in CSV:", df.columns)

# -----------------------------
# Step 2: Separate features and labels
# -----------------------------
X = df.drop(columns=['Label'])
y = df['Label']

print(f"Features shape: {X.shape}, Labels shape: {y.shape}")

# -----------------------------
# Step 3: Split into training/testing
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Train Random Forest
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# Step 5: Evaluate
# -----------------------------
y_pred = model.predict(X_test)
print("\n✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# Step 6: Save model
# -----------------------------
model_path = "D:/cardiac_project/ecg_model.pkl"
joblib.dump(model, model_path)
print(f"\n🎉 Model saved at: {model_path}")
