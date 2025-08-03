import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("food_data.csv")

# Convert 'Date' column to datetime format (if not already)
df['Date'] = pd.to_datetime(df['Date'], format='%d.%m.%Y')


# Group by Date and calculate average utilization rate
daily_util = df.groupby('Date')['Utilization_Rate'].mean().reset_index()

# Plot utilization trend over time
plt.figure(figsize=(10, 5))
plt.plot(daily_util['Date'], daily_util['Utilization_Rate'], marker='o', color='teal', linestyle='--')
plt.title("Average Utilization Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Utilization Rate")
plt.grid(True)
plt.tight_layout()
plt.show()

# 3.7 Most Wasted Dishes
top_waste = df.groupby('Dish')['Wastage'].sum().sort_values(ascending=False).head(5)

plt.figure(figsize=(8, 6))
top_waste.plot(kind='bar', color='tomato')
plt.title('Top 5 Most Wastage Dishes')
plt.ylabel('Total Wastage')
plt.xlabel('Dish')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

