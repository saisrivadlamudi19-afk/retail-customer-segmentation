import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load customer segments
rfm = pd.read_csv("data/processed/customer_segments.csv")

# Analyse cluster characteristics
profile = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean",
    "Cluster": "count"
}).rename(columns={"Cluster": "Number_of_Customers"})

print("\nCustomer Segment Profile:")
print(profile.round(2))

# Visualize cluster characteristics
profile[["Recency", "Frequency", "Monetary"]].plot(
    kind="bar",
    subplots=True,
    figsize=(10, 8),
    layout=(3, 1),
    legend=False
)

plt.suptitle("Customer Segment Analysis")
plt.tight_layout()
plt.show()

# Save profile
profile.to_csv("data/processed/segment_profile.csv")

print("\nCustomer profiling completed successfully!")

