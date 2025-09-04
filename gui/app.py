import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import numpy as np

# Load model and label encoder
model = joblib.load("model/kidney_model.pkl")
label_encoder = joblib.load("model/label_encoder.pkl")

# Features
numerical_features = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"
]

categorical_features = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["present", "notpresent"],
    "ba": ["present", "notpresent"],
    "htn": ["yes", "no"],
    "dm": ["yes", "no"],
    "cad": ["yes", "no"],
    "appet": ["good", "poor"],
    "pe": ["yes", "no"],
    "ane": ["yes", "no"]
}

all_features = numerical_features + list(categorical_features.keys())

# GUI setup
root = tk.Tk()
root.title("Kidney Disease Prediction")
root.geometry("700x750")
root.configure(bg="#f0f4f7")

title = tk.Label(root, text="Chronic Kidney Disease Predictor", font=("Arial", 20, "bold"), bg="#f0f4f7", fg="#2b2b2b")
title.pack(pady=20)

frame = tk.Frame(root, bg="#f0f4f7")
frame.pack()

entries = {}

def get_row_col(index):
    return index // 2, index % 2

# Create form layout
for idx, feature in enumerate(all_features):
    row, col = get_row_col(idx)
    label = tk.Label(frame, text=feature.upper(), font=("Arial", 10, "bold"), bg="#f0f4f7")
    label.grid(row=row, column=col*2, padx=10, pady=8, sticky="e")

    if feature in categorical_features:
        combo = ttk.Combobox(frame, values=categorical_features[feature], state="readonly", width=20)
        combo.grid(row=row, column=col*2 + 1, padx=10, pady=8)
        combo.set(categorical_features[feature][0])
        entries[feature] = combo
    else:
        entry = tk.Entry(frame, width=22)
        entry.grid(row=row, column=col*2 + 1, padx=10, pady=8)
        entries[feature] = entry

# Predict function
def predict():
    try:
        input_data = []
        for feature in all_features:
            val = entries[feature].get().strip()

            if feature in categorical_features:
                val = val.lower()
                if val in ["yes", "present", "good", "normal"]:
                    val = 1
                else:
                    val = 0
            else:
                val = float(val)

            input_data.append(val)

        prediction = model.predict([input_data])[0]
        label = label_encoder.inverse_transform([prediction])[0]

        messagebox.showinfo("Prediction", f"🩺 Result: {label.upper()}")
    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {e}")

# Predict button
tk.Button(root, text="Predict", command=predict, font=("Arial", 14), bg="#28a745", fg="white", width=20).pack(pady=30)

root.mainloop()
