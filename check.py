import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("food_data.csv")

# Group by Dish and sum up Quantity_Sold and Wastage
grouped = df.groupby('Dish')[['Quantity_Sold', 'Wastage']].sum()

# Plot stacked bar chart
grouped.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='Set3')
plt.title("Quantity Sold vs Wastage per Dish")
plt.xlabel("Dish")
plt.ylabel("Total Quantity")
plt.legend(title="Metric")
plt.tight_layout()
plt.show()
