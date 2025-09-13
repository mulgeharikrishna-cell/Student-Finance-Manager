# predictive_model.py
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Sample expense data
data = {
    'ds': pd.date_range(start='2024-01-01', periods=180, freq='D'),
    'y': [500 + i*2 + (50 * (i % 7 == 0)) for i in range(180)]  # Simulated spending pattern
}
df = pd.DataFrame(data)

# Train model
model = Prophet()
model.fit(df)

# Forecast next 30 days
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# Plot forecast
fig = model.plot(forecast)
plt.title("Predicted Daily Spending")
plt.xlabel("Date")
plt.ylabel("Amount (₹)")
plt.show()