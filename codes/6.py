# Set 6 -- Gradient Descent Algorithm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Advertising.csv")

# Display first 5 rows
print(df.head())

# Input and output
X = df[['TV', 'Radio', 'Newspaper']].values
y = df['Sales'].values

# Feature scaling
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Initialize parameters
m = len(y)
w = np.zeros(X.shape[1])
b = 0
alpha = 0.01
iterations = 1000
cost_history = []

# Gradient Descent
for i in range(iterations):
    y_pred = np.dot(X, w) + b
    error = y_pred - y

    dw = np.dot(X.T, error) / m
    db = np.sum(error) / m

    w = w - alpha * dw
    b = b - alpha * db

    cost = np.sum(error ** 2) / (2 * m)
    cost_history.append(cost)

# Display parameters
print("Weights:", w)
print("Bias:", b)
print("Final Cost:", cost_history[-1])

# Plot cost function
plt.plot(cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Gradient Descent Cost Function")
plt.show()
