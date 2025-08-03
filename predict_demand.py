import pandas as pd
import joblib
from datetime import datetime

# Load model and encoder
model = joblib.load('demand_model.pkl')
encoder = joblib.load('encoder.pkl')

# Extract and display available dishes
dish_categories = list(encoder.categories_[0])
print("\n🍽️ Available Dishes:")
for dish in dish_categories:
    print(f" - {dish}")

# Get user input for dish
dish_input = input("\n👉 Enter Dish Name from above list: ").strip().lower()

# Case-insensitive match with encoder categories
matched_dish = next((d for d in dish_categories if d.lower() == dish_input), None)

if not matched_dish:
    print(f"\n❌ Error: '{dish_input}' is not a recognized dish.")
    print("✅ Please choose from the list above.")
    exit()

# Get date input
date_str = input("📅 Enter Date (YYYY-MM-DD): ").strip()
date_obj = datetime.strptime(date_str, "%Y-%m-%d")
day_name = date_obj.strftime("%A")

# Prepare input data
input_df = pd.DataFrame([[matched_dish, day_name]], columns=['Dish', 'Day'])
input_encoded = encoder.transform(input_df)

# Predict
prediction = model.predict(input_encoded)[0]
prediction = max(0, round(prediction))

# Display result
print(f"\n🔮 For '{matched_dish}' on {day_name}, {date_obj.strftime('%d %B %Y')}...")
print(f"📦 Recommended quantity to prepare: {prediction} units\n")
