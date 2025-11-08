import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --------------------------
# Step 1: Load the dataset
# --------------------------
csv_path = "D:/ecg_dataset.csv"  # Make sure this is correct
df = pd.read_csv(csv_path)

# Check columns
print("Columns in CSV:", df.columns)

# --------------------------
# Step 2: Prepare features and labels
# --------------------------
# Replace 'Label' with your actual label column name if different
label_column = 'Label' if 'Label' in df.columns else 'label'

X = df.drop(columns=[label_column])
y = df[label_column]

print(f"Features shape: {X.shape}, Labels shape: {y.shape}")

# --------------------------
# Step 3: Split dataset
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------
# Step 4: Train Random Forest model
# --------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --------------------------
# Step 5: Evaluate model
# --------------------------
y_pred = model.predict(X_test)
print("\n✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --------------------------
# Step 6: Save the trained model
# --------------------------
model_path = "D:/cardio_project/ecg_model.pkl"
joblib.dump(model, model_path)
print(f"\n🎉 Training complete! Model saved at: {model_path}")
