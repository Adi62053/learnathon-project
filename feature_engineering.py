import pandas as pd

# Load raw data
df = pd.read_csv('food_data.csv')

# Convert Date to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Extract Day of the week
df['Day'] = df['Date'].dt.day_name()

# Save to final.csv for training
df.to_csv('final.csv', index=False)

print("✅ Feature engineering complete. Saved as 'final.csv'")
