import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import joblib
import os

# Load dataset
df = pd.read_csv("kidney_disease_large.csv")

# Remove rows with missing target
df = df.dropna(subset=["classification"])

# Encode the target labels
label_encoder = LabelEncoder()
df["classification"] = label_encoder.fit_transform(df["classification"])  # ckd = 0 or 1

# Define categorical columns
categorical_cols = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]

# Encode categorical columns
for col in categorical_cols:
    df[col] = df[col].astype(str)
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Convert numeric columns to float and handle errors
for col in df.columns:
    if col not in categorical_cols + ["classification"]:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing values with column mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Split features and target
X = df.drop("classification", axis=1)
y = df["classification"]

# Apply SMOTE
print("Before SMOTE:\n", y.value_counts())
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print("After SMOTE:\n", pd.Series(y_resampled).value_counts())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model and encoder
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/kidney_model.pkl")
joblib.dump(label_encoder, "model/label_encoder.pkl")

print("✅ Model and encoder saved successfully.")
