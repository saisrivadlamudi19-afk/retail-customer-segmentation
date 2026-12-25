import pandas as pd

# Load the retail dataset
df = pd.read_csv("data/raw/online_retail_dataset.csv")

# Display the first 5 rows
print(df.head())

# Display dataset information
print(df.info())

# Display column names
print(df.columns)
# Check dataset dimensions
print("Dataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Number of unique customers
print("\nUnique Customers:", df["CustomerID"].nunique())
# Data quality check

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Duplicate Rows:")
print(df.duplicated().sum())

print("\nNegative Quantity Records:")
print((df["Quantity"] < 0).sum())

print("\nZero or Negative Price Records:")
print((df["UnitPrice"] <= 0).sum())
# Investigate negative quantity records
print("\nSample Negative Quantity Records:")
print(
    df[df["Quantity"] < 0][
        ["InvoiceNo", "StockCode", "Quantity",
         "InvoiceDate", "CustomerID", "UnitPrice"]
    ].head(10)
)

# Investigate zero price records
print("\nSample Zero Price Records:")
print(
    df[df["UnitPrice"] == 0][
        ["InvoiceNo", "StockCode", "Description",
         "Quantity", "CustomerID", "UnitPrice"]
    ].head(10)
)

# Check missing customer IDs
print("\nMissing Customer IDs:")
print(df["CustomerID"].isnull().sum())
# Investigate zero or negative prices

print("\nSample Zero or Negative Price Records:")

print(
    df[df["UnitPrice"] <= 0][
        ["InvoiceNo", "StockCode", "Description",
         "Quantity", "CustomerID", "UnitPrice"]
    ].head(10)
)
