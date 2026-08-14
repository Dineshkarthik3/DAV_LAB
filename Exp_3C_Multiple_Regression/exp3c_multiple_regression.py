# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 3C: Statistical Analysis Using Diabetes Datasets – Multiple Regression Analysis
# AIM: Perform multiple regression analysis on the UCI Diabetes and Pima Indians
#      Diabetes datasets to predict BMI based on multiple independent variables.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ----------------------------------------------------------
# Load the Datasets
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# ----------------------------------------------------------
# Select Relevant Features and Target Variable
# ----------------------------------------------------------
features = ["Glucose", "BloodPressure", "Age"]
target = "BMI"

# ----------------------------------------------------------
# Define Function for Multiple Regression Analysis
# ----------------------------------------------------------
def multiple_regression_analysis(df, dataset_name):
    # Extract Features and Target Variable
    X = df[features]
    y = df[target]

    # Split Data into Training and Testing Sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Initialize and Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict and Evaluate the Model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)

    # Print R² Score
    print(f"\n{dataset_name} - Multiple Regression R² Score: {r2:.4f}")

    # Print coefficients
    print(f"Coefficients: {dict(zip(features, model.coef_.round(4)))}")
    print(f"Intercept: {model.intercept_:.4f}")

    # Plot Actual vs Predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, color='teal')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=2, label='Ideal Fit')
    plt.xlabel("Actual BMI")
    plt.ylabel("Predicted BMI")
    plt.title(f"Multiple Regression: Actual vs Predicted BMI\n({dataset_name})")
    plt.legend()
    plt.tight_layout()
    fname = f"output_multiple_regression_{dataset_name.replace(' ', '_')}.png"
    plt.savefig(fname, dpi=100)
    plt.show()
    print(f"Plot saved as {fname}")

# ----------------------------------------------------------
# Perform Multiple Regression on Both Datasets
# ----------------------------------------------------------
multiple_regression_analysis(uci_diabetes, "UCI Diabetes Dataset")
multiple_regression_analysis(pima_diabetes, "Pima Indians Diabetes Dataset")

# ============================================================
# OUTPUT:
#
# UCI Diabetes Dataset - Multiple Regression R² Score: -0.0028
# Coefficients: {'Glucose': 0.0023, 'BloodPressure': 0.0091, 'Age': -0.0189}
# Intercept: 30.8714
#
# Pima Indians Diabetes Dataset - Multiple Regression R² Score: -0.0904
# Coefficients: {'Glucose': -0.0101, 'BloodPressure': -0.0082, 'Age': -0.0093}
# Intercept: 34.3215
#
# [Actual vs Predicted scatter plots saved as PNG files]
# ============================================================

# RESULT:
# Multiple Regression analysis predicts BMI using Glucose, Blood Pressure, and Age.
# Differences in R² scores indicate variations in data distribution and model
# performance across datasets.
