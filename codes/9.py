# Set 9 -- Time-Series Forecasting Using ARIMA
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
df = pd.read_csv("AirPassengers.csv")

# Display first 5 rows
print(df.head())

# Convert Month to date
df['Month'] = pd.to_datetime(df['Month'])

# Set Month as index
df.set_index('Month', inplace=True)

# Select time-series data
data = df['Passengers']

# Build ARIMA model
model = ARIMA(data, order=(1, 1, 1))
model_fit = model.fit()

# Display model parameters
print("Model Parameters:")
print(model_fit.params)

# Forecast next 12 months
forecast = model_fit.forecast(steps=12)
print("Forecasted Values:")
print(forecast)

# Plot actual and forecast values
plt.plot(data, label="Actual")
plt.plot(forecast, label="Forecast")
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.title("ARIMA Forecast")
plt.legend()
plt.show()
