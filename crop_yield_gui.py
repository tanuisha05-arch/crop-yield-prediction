# Crop Yield Prediction with GUI
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import tkinter as tk
from tkinter import ttk, messagebox

# Step 1: Load and preprocess dataset
data = pd.read_csv("crop_yield.csv")
data = pd.get_dummies(data, columns=['Season'], drop_first=True)

# Features and target
X = data.drop('Yield', axis=1)
y = data['Yield']

# Split data and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Step 2: GUI setup
root = tk.Tk()
root.title("Crop Yield Prediction")
root.geometry("400x400")
root.resizable(False, False)

# Function to predict yield
def predict_yield():
    try:
        temp = float(temp_entry.get())
        rain = float(rain_entry.get())
        ph = float(ph_entry.get())
        fert = float(fert_entry.get())
        season = season_var.get()
        
        # Prepare input dataframe
        input_data = pd.DataFrame({
            'Temperature':[temp],
            'Rainfall':[rain],
            'Soil_pH':[ph],
            'Fertilizer':[fert],
            'Season_Winter':[1 if season=="Winter" else 0]
        })
        
        prediction = model.predict(input_data)
        result_label.config(text=f"Predicted Yield: {prediction[0]:.2f} kg/ha")
    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values.")

# Labels and entries
tk.Label(root, text="Temperature (°C):").pack(pady=5)
temp_entry = tk.Entry(root)
temp_entry.pack(pady=5)

tk.Label(root, text="Rainfall (mm):").pack(pady=5)
rain_entry = tk.Entry(root)
rain_entry.pack(pady=5)

tk.Label(root, text="Soil pH:").pack(pady=5)
ph_entry = tk.Entry(root)
ph_entry.pack(pady=5)

tk.Label(root, text="Fertilizer (kg/ha):").pack(pady=5)
fert_entry = tk.Entry(root)
fert_entry.pack(pady=5)

tk.Label(root, text="Season:").pack(pady=5)
season_var = tk.StringVar(value="Summer")
season_menu = ttk.Combobox(root, textvariable=season_var, values=["Summer","Winter"], state="readonly")
season_menu.pack(pady=5)

# Predict button
tk.Button(root, text="Predict Yield", command=predict_yield, bg="lightgreen").pack(pady=15)

# Result label
result_label = tk.Label(root, text="", font=("Helvetica", 14))
result_label.pack(pady=10)

root.mainloop()
