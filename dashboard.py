import streamlit as st
import pandas as pd
import joblib
from datetime import date

# Load model and encoder
model = joblib.load('demand_model.pkl')
encoder = joblib.load('encoder.pkl')

# Load food data
df = pd.read_csv('food_data.csv')
df['Date'] = pd.to_datetime(df['Date'])

# Get latest available dishes
latest = df[df['Date'] == df['Date'].max()]
dishes = latest['Dish'].unique()

st.title("🍽️ Food Demand Predictor")

# Dish selector
dish = st.selectbox("Choose a dish", dishes)

# Show available quantity
available = latest[latest['Dish'] == dish]['Available_quantity'].values[0]
st.info(f"In Stock: {available} units")

# Date input
selected_date = st.date_input("Select a date", value=date.today())
day = selected_date.strftime("%A")

# Predict demand
if st.button("Predict Demand"):
    input_df = pd.DataFrame([[dish, day]], columns=['Dish', 'Day'])
    encoded_input = encoder.transform(input_df)
    predicted = model.predict(encoded_input)[0]
    predicted = max(0, round(predicted))
    st.success(f"**Predicted Demand: {predicted} units**")

# Show demand trend for the selected dish
st.subheader("📈 Demand Trend for Selected Dish")

trend_df = df[df['Dish'] == dish].groupby('Date')['Quantity_Sold'].sum().reset_index()
trend_df = trend_df.sort_values('Date')

st.line_chart(trend_df.set_index('Date'))
