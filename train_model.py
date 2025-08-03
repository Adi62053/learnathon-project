import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
import joblib

# Load the cleaned and feature-engineered data
df = pd.read_csv('final.csv')

# Prepare features
X = df[['Dish', 'Day']]  # categorical features
y = df['Quantity_Sold']  # target

# One-hot encode categorical features
encoder = OneHotEncoder()
X_encoded = encoder.fit_transform(X)

# Train a simple linear regression model
model = LinearRegression()
model.fit(X_encoded, y)

# Save model and encoder
joblib.dump(model, 'demand_model.pkl')
joblib.dump(encoder, 'encoder.pkl')

print("✅ Model trained and saved successfully!")
