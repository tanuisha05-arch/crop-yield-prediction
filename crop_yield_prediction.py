# Crop Yield Prediction Mini Project
# Author: Your Name
# Date: YYYY-MM-DD

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load Dataset
data = pd.read_csv("crop_yield.csv")
print("Dataset Loaded Successfully!\n")
print(data.head(), "\n")

# Step 3: Preprocess Data
# Convert categorical columns (Season) to numeric
data = pd.get_dummies(data, columns=['Season'], drop_first=True)
print("Data After Encoding:\n", data.head(), "\n")

# Step 4: Split Features and Target
X = data.drop('Yield', axis=1)
y = data['Yield']

# Step 5: Split Data into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Data Split into Training and Testing Sets.\n")

# Step 6: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)
print("Model Trained Successfully!\n")

# Step 7: Predict and Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}\n")

# Step 8: Make a New Prediction
new_data = pd.DataFrame({
    'Temperature':[28],
    'Rainfall':[350],
    'Soil_pH':[6.7],
    'Fertilizer':[55],
    'Season_Winter':[1]  # 0 for Summer, 1 for Winter
})
predicted_yield = model.predict(new_data)
print(f"Predicted Yield for New Data: {predicted_yield[0]:.2f}\n")

# Step 9: Optional Data Visualization
plt.figure(figsize=(8,5))
sns.scatterplot(x='Temperature', y='Yield', data=data)
plt.title("Temperature vs Crop Yield")
plt.xlabel("Temperature (°C)")
plt.ylabel("Yield (kg/ha)")
plt.show()
