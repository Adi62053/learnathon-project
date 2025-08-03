# model_building.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Load the dataset
df = pd.read_csv('food_data.csv')

# Convert 'Date' to datetime (already done earlier, but do again just in case)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# 🎯 Target column
target = 'Quantity_Sold'

# 🧾 Feature columns
features = ['Dish', 'Rate', 'Available_quantity']

# ✅ Extract features and target
X = df[features]
y = df[target]

# 🧠 One-hot encode the 'Dish' column
encoder = OneHotEncoder(sparse_output=False)

encoded_dishes = encoder.fit_transform(X[['Dish']])

# 🔁 Convert to DataFrame and merge with other features
encoded_df = pd.DataFrame(encoded_dishes, columns=encoder.get_feature_names_out(['Dish']))
X_encoded = pd.concat([encoded_df, X[['Rate', 'Available_quantity']].reset_index(drop=True)], axis=1)

# 🔀 Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Print shapes to confirm
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)
