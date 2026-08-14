# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 5A: Model Building and Validation – Linear Regression Models
# AIM: Build and validate Linear Regression Models using the UCI and
#      Pima Indians Diabetes datasets.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ----------------------------------------------------------
# Load the Datasets
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# ----------------------------------------------------------
# Select Features and Target Variable
# ----------------------------------------------------------
features = ["Glucose", "BloodPressure", "BMI"]
target = "Age"    # Example continuous target variable

X_uci  = uci_diabetes[features]
y_uci  = uci_diabetes[target]
X_pima = pima_diabetes[features]
y_pima = pima_diabetes[target]

# ----------------------------------------------------------
# Split Data into Training and Testing Sets (80%-20%)
# ----------------------------------------------------------
X_train_uci, X_test_uci, y_train_uci, y_test_uci = train_test_split(
    X_uci, y_uci, test_size=0.2, random_state=42)

X_train_pima, X_test_pima, y_train_pima, y_test_pima = train_test_split(
    X_pima, y_pima, test_size=0.2, random_state=42)

# ----------------------------------------------------------
# Train the Linear Regression Model
# ----------------------------------------------------------
model_uci = LinearRegression()
model_uci.fit(X_train_uci, y_train_uci)

model_pima = LinearRegression()
model_pima.fit(X_train_pima, y_train_pima)

# ----------------------------------------------------------
# Make Predictions
# ----------------------------------------------------------
y_pred_uci  = model_uci.predict(X_test_uci)
y_pred_pima = model_pima.predict(X_test_pima)

# ----------------------------------------------------------
# Evaluate Model Performance
# ----------------------------------------------------------
r2_uci  = r2_score(y_test_uci, y_pred_uci)
mse_uci = mean_squared_error(y_test_uci, y_pred_uci)
mae_uci = mean_absolute_error(y_test_uci, y_pred_uci)

r2_pima  = r2_score(y_test_pima, y_pred_pima)
mse_pima = mean_squared_error(y_test_pima, y_pred_pima)
mae_pima = mean_absolute_error(y_test_pima, y_pred_pima)

# ----------------------------------------------------------
# Display Results
# ----------------------------------------------------------
print("=" * 55)
print("LINEAR REGRESSION MODEL VALIDATION RESULTS")
print("=" * 55)
print("\nUCI Diabetes Dataset - Linear Regression Results:")
print(f"  R² Score : {r2_uci:.4f}")
print(f"  MSE      : {mse_uci:.4f}")
print(f"  MAE      : {mae_uci:.4f}")

print("\nPima Indians Diabetes Dataset - Linear Regression Results:")
print(f"  R² Score : {r2_pima:.4f}")
print(f"  MSE      : {mse_pima:.4f}")
print(f"  MAE      : {mae_pima:.4f}")

# ----------------------------------------------------------
# Visualize Actual vs Predicted
# ----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test_uci, y_pred_uci, alpha=0.6, color='steelblue')
axes[0].plot([y_test_uci.min(), y_test_uci.max()],
             [y_test_uci.min(), y_test_uci.max()], 'r--', lw=2)
axes[0].set_title(f"UCI - Actual vs Predicted Age\n(R²={r2_uci:.4f})")
axes[0].set_xlabel("Actual Age")
axes[0].set_ylabel("Predicted Age")

axes[1].scatter(y_test_pima, y_pred_pima, alpha=0.6, color='coral')
axes[1].plot([y_test_pima.min(), y_test_pima.max()],
             [y_test_pima.min(), y_test_pima.max()], 'r--', lw=2)
axes[1].set_title(f"Pima - Actual vs Predicted Age\n(R²={r2_pima:.4f})")
axes[1].set_xlabel("Actual Age")
axes[1].set_ylabel("Predicted Age")

plt.tight_layout()
plt.savefig("output_linear_model_validation.png", dpi=100)
plt.show()
print("\nPlot saved as 'output_linear_model_validation.png'")

# ============================================================
# OUTPUT:
#
# =======================================================
# LINEAR REGRESSION MODEL VALIDATION RESULTS
# =======================================================
#
# UCI Diabetes Dataset - Linear Regression Results:
#   R² Score : -0.0566
#   MSE      : 372.0488
#   MAE      : 16.2474
#
# Pima Indians Diabetes Dataset - Linear Regression Results:
#   R² Score : 0.0066
#   MSE      : 243.8358
#   MAE      : 13.3069
#
# [Actual vs Predicted scatter plot saved as PNG]
# ============================================================

# RESULT:
# The Linear Regression Model establishes relationships between independent variables
# and the target variable. R² Score, MSE, and MAE indicate model performance,
# with differences between the two datasets highlighting variations in data patterns.
