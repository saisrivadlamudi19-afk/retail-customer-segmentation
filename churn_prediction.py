from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import pandas as pd
import os

os.makedirs(
    "data/processed/figures",
    exist_ok=True
)

# Load dataset
df = pd.read_csv("data/processed/retail_cleaned.csv")

# Convert invoice date
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"], errors="coerce"
)

# Remove records without customer ID or date
df = df.dropna(subset=["CustomerID", "InvoiceDate"])

# Set observation date             
snapshot_date = df["InvoiceDate"].max()

# Calculate customer-level information
customer_data = df.groupby("CustomerID").agg(
    LastPurchase=("InvoiceDate", "max"),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalSales", "sum"),
    Quantity=("Quantity", "sum")
).reset_index()

# Save prepared data
customer_data.to_csv(
    "data/processed/churn_data.csv",
    index=False
)
# STEP 1: Create 30-Day Future Churn Dataset

import pandas as pd
import numpy as np

# Latest date in the dataset
end_date = df["InvoiceDate"].max()

# Set prediction cutoff: 30 days before the end
cutoff_date = end_date - pd.Timedelta(days=30)

# Historical data: used to create customer features
historical_data = df[
    df["InvoiceDate"] <= cutoff_date
].copy()

# Future data: used ONLY to create churn labels
future_data = df[
    (df["InvoiceDate"] > cutoff_date) &
    (df["InvoiceDate"] <= end_date)
].copy()

# Create historical customer features
customer_data = historical_data.groupby(
    "CustomerID"
).agg(
    LastPurchase=("InvoiceDate", "max"),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalSales", "sum"),
    Quantity=("Quantity", "sum")
).reset_index()

# Calculate recency at the prediction cutoff
customer_data["Recency"] = (
    cutoff_date - customer_data["LastPurchase"]
).dt.days

# Customers who purchased during the future 30 days
future_customers = future_data["CustomerID"].unique()

# Churn = 1 means no purchase during the next 30 days
customer_data["Churn"] = (
    ~customer_data["CustomerID"].isin(future_customers)
).astype(int)

# Save the prepared dataset
customer_data.to_csv(
    "data/processed/churn_data.csv",
    index=False
)

print("30-Day Churn Dataset Created!")

print("\nCustomer data:")
print(customer_data.head())

print("\nChurn distribution:")
print(customer_data["Churn"].value_counts())

print("\nDataset shape:", customer_data.shape)

print("\nPrediction cutoff:", cutoff_date)
print("Prediction period ends:", end_date)

print("\n30-Day churn data saved successfully!")

# STEP 2: Machine Learning - Random Forest

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    roc_auc_score
)
import joblib

# Select input features
# Select input features

X = customer_data[
    ["Frequency", "Monetary", "Quantity", "Recency"]
]

# Target variable
y = customer_data["Churn"]
# Recency is excluded because it directly defines Churn.
X_all = customer_data[
    ["Frequency", "Monetary", "Quantity", "Recency"]
]

# Target variable
y = customer_data["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight=None,
    n_jobs=-1
)
# STEP 2A: Apply SMOTE to balance training data

# STEP 2A: Scale features before SMOTE

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 2A: Scale Training Data

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE only to training data

smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled,
    y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_resampled.value_counts())


# STEP 2B: Random Forest

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_resampled, y_train_resampled)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]


# STEP 2C: Logistic Regression

from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

lr_model.fit(X_train_resampled, y_train_resampled)

y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]


# STEP 2D: Evaluate Random Forest and Logistic Regression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("\nRANDOM FOREST EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\nLOGISTIC REGRESSION EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_lr))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))


# Save models and scaler

joblib.dump(
    model,
    "data/processed/random_forest_model.pkl"
)

joblib.dump(
    lr_model,
    "data/processed/logistic_regression_model.pkl"
)

joblib.dump(
    scaler,
    "data/processed/churn_scaler.pkl"
)

print("\nBoth models and scaler saved successfully!")
# STEP 3: Model Visualization

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Active", "Churned"],
    cmap="Blues"
)

plt.title("Customer Churn - Confusion Matrix")
plt.savefig(
    "data/processed/figures/churn_confusion_matrix.png"
)
plt.show()

# Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values()

importance.plot(kind="barh")

plt.title("Customer Churn - Feature Importance")
plt.xlabel("Importance")

plt.tight_layout()
plt.savefig(
    "data/processed/figures/churn_feature_importance.png"
)
plt.show()

print("Churn visualizations generated successfully!")
# STEP 4: Generate Customer Churn Predictions
# STEP 4: Generate Customer Churn Predictions

# STEP 4: Generate Customer Churn Predictions

# Use the same features used during model training
X_all = customer_data[
    ["Frequency", "Monetary", "Quantity", "Recency"]
]

# Apply the fitted scaler
X_all_scaled = scaler.transform(X_all)

# Predict churn for all customers
customer_data["Predicted_Churn"] = model.predict(
    X_all_scaled
)

# Calculate churn probability
customer_data["Churn_Probability"] = (
    model.predict_proba(X_all_scaled)[:, 1]
)

# Assign risk levels
customer_data["Risk_Level"] = customer_data[
    "Churn_Probability"
].apply(
    lambda x: "High Risk" if x >= 0.70
    else "Medium Risk" if x >= 0.40
    else "Low Risk"
)

# Save predictions
customer_data.to_csv(
    "data/processed/customer_churn_predictions.csv",
    index=False
)

print("\nCustomer Churn Predictions Generated!")

print(customer_data[
    ["CustomerID", "Churn_Probability",
     "Predicted_Churn", "Risk_Level"]
].head())

print("\nPrediction file saved successfully!")