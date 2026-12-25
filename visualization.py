import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load customer segmentation data
df = pd.read_csv("data/processed/customer_segments.csv")

# Create folder for graphs
output_folder = Path("data/processed/figures")
output_folder.mkdir(parents=True, exist_ok=True)

# Calculate cluster statistics
cluster_summary = df.groupby("Cluster").agg(
    Customers=("CustomerID", "count"),
    Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"),
    Monetary=("Monetary", "mean")
)

print("\nCustomer Cluster Summary:")
print(cluster_summary.round(2))

# GRAPH 1: Customer Distribution
plt.figure(figsize=(8, 5))
cluster_summary["Customers"].plot(kind="bar")

plt.title("Customer Distribution by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_folder / "customer_distribution.png")
plt.show()

# GRAPH 2: Average Recency
plt.figure(figsize=(8, 5))
cluster_summary["Recency"].plot(kind="bar")

plt.title("Average Recency by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Recency (Days)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_folder / "average_recency.png")
plt.show()

# GRAPH 3: Average Frequency
plt.figure(figsize=(8, 5))
cluster_summary["Frequency"].plot(kind="bar")

plt.title("Average Purchase Frequency by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Frequency")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_folder / "average_frequency.png")
plt.show()

# GRAPH 4: Average Monetary Value
plt.figure(figsize=(8, 5))
cluster_summary["Monetary"].plot(kind="bar")

plt.title("Average Monetary Value by Cluster")
plt.xlabel("Customer Cluster")
plt.ylabel("Average Monetary Value")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(output_folder / "average_monetary.png")
plt.show()

print("\nAll visualizations created successfully!")
print("Graphs saved in:", output_folder)