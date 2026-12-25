import pandas as pd

# Load customer segmentation results
rfm = pd.read_csv("data/processed/customer_segments.csv")

print("\n========== BUSINESS INSIGHTS ==========")

# Generate cluster profiles
profile = rfm.groupby("Cluster").agg(
    Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"),
    Monetary=("Monetary", "mean"),
    Number_of_Customers=("CustomerID", "count")
).round(2)

# Identify cluster characteristics using actual values
for cluster, row in profile.iterrows():

    recency = row["Recency"]
    frequency = row["Frequency"]
    monetary = row["Monetary"]
    customers = int(row["Number_of_Customers"])

    print(f"\nCluster {cluster}")
    print("Number of Customers:", customers)
    print("Average Recency:", recency)
    print("Average Frequency:", frequency)
    print("Average Monetary:", monetary)

    if monetary >= profile["Monetary"].quantile(0.75):
        insight = "High-value customers: Focus on VIP benefits and retention."

    elif recency >= profile["Recency"].quantile(0.75):
        insight = "Recently inactive customers: Consider re-engagement campaigns."

    elif frequency >= profile["Frequency"].quantile(0.75):
        insight = "Frequent customers: Encourage loyalty through reward programs."

    else:
        insight = "Developing customers: Encourage repeat purchases."

    print("Business Insight:", insight)

# Save business insights
profile.to_csv("data/processed/business_insights.csv")

print("\nBusiness Insights Generated Successfully!")