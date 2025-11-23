!pip install pandas numpy scikit-learn matplotlib seaborn

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Creating a sample dataset
data = {
    "Rainfall": [120, 200, 150, 90, 300, 400, 230, 110, 250, 180],
    "Temperature": [22, 25, 24, 20, 30, 32, 28, 21, 27, 23],
    "Fertilizer": [50, 60, 55, 40, 70, 80, 65, 45, 68, 58],
    "Soil_Type": [1, 2, 1, 3, 2, 1, 2, 3, 1, 2],  # Encoded
    "Yield": [2.8, 3.5, 3.1, 2.0, 4.2, 4.8, 3.9, 2.3, 4.0, 3.3]
}

df = pd.DataFrame(data)

print("Dataset Preview:")
print(df.head())

# DATA VISUALIZATION
sns.pairplot(df)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, cmap="viridis")
plt.title("Feature Correlation")
plt.show()

# DATA SPLIT
X = df.drop("Yield", axis=1)
y = df["Yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODEL TRAINING (Random Forest)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# MODEL PREDICTION
y_pred = model.predict(X_test)

print("\nPredicted Yield:", y_pred)
print("Actual Yield:", y_test.values)

# MODEL EVALUATION
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# FEATURE IMPORTANCE PLOT
importances = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(7, 4))
plt.barh(feature_names, importances)
plt.xlabel("Importance")
plt.title("Feature Importance for Crop Yield Prediction")
plt.show()

# PREDICT NEW VALUES
new_data = np.array([[180, 24, 60, 2]])  # Example: Rainfall, Temp, Fertilizer, Soil_Type
predicted_yield = model.predict(new_data)

print("\nPredicted Yield for new conditions:", predicted_yield[0])
