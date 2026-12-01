# Set 3 -- Multiple Linear Regression and Residual Analysis
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("student_performance.csv")

# Remove rows with missing values in required columns
df = df.dropna(subset=[
    'Study_Hours', 'Attendance', 'Internal_Marks', 'Final_Marks'
])

# Input and output
X = df[['Study_Hours', 'Attendance', 'Internal_Marks']]
y = df['Final_Marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Residual analysis
residuals = y_test - y_pred
print("Actual Values:", list(y_test))
print("Predicted Values:", list(y_pred))
print("Residuals:", list(residuals))

# Residual plot
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red')
plt.xlabel("Predicted Marks")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.show()

# Residual distribution
plt.hist(residuals, bins=5)
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.show()
