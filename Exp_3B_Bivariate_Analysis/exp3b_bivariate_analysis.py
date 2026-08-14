# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 3B: Bivariate Analysis - Linear and Logistic Regression Modeling
# AIM: Perform Bivariate Analysis on the UCI Diabetes Dataset and Pima Indians
#      Diabetes Dataset using Linear Regression and Logistic Regression.
# ============================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

# ----------------------------------------------------------
# Load the Datasets
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# ----------------------------------------------------------
# Display first few rows
# ----------------------------------------------------------
print("UCI Diabetes Dataset Sample:\n", uci_diabetes.head())
print("\nPima Indians Diabetes Dataset Sample:\n", pima_diabetes.head())

# ----------------------------------------------------------
# Linear Regression (Glucose vs BMI)
# ----------------------------------------------------------
def linear_regression_analysis(df, x_column, y_column, title_prefix=""):
    X = df[[x_column]]        # Independent variable
    Y = df[y_column]          # Dependent variable

    model = LinearRegression()
    model.fit(X, Y)
    Y_pred = model.predict(X)

    r2 = r2_score(Y, Y_pred)
    print(f"\n{title_prefix} Linear Regression (Predicting {y_column} using {x_column}):")
    print(f"R² Score: {r2:.4f}")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.scatter(X, Y, color='blue', label='Actual Data', alpha=0.6)
    plt.plot(X, Y_pred, color='red', linewidth=2, label='Regression Line')
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f"Linear Regression: {x_column} vs. {y_column} ({title_prefix})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"output_linear_regression_{title_prefix.replace(' ', '_')}.png", dpi=100)
    plt.show()
    print(f"Plot saved as output_linear_regression_{title_prefix.replace(' ', '_')}.png")

# Apply Linear Regression on both datasets
linear_regression_analysis(uci_diabetes, "Glucose", "BMI", "UCI")
linear_regression_analysis(pima_diabetes, "Glucose", "BMI", "Pima")

# ----------------------------------------------------------
# Logistic Regression (Predicting Diabetes)
# ----------------------------------------------------------
def logistic_regression_analysis(df, features, target, title_prefix=""):
    X = df[features]
    Y = df[target]

    # Splitting dataset
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"\n{title_prefix} Logistic Regression (Predicting {target} using {features}):")
    print(f"Accuracy Score: {accuracy:.4f}")

# Select features and target
features = ["Glucose", "BloodPressure", "BMI", "Age"]
target = "Outcome"

# Apply Logistic Regression on both datasets
logistic_regression_analysis(uci_diabetes, features, target, "UCI")
logistic_regression_analysis(pima_diabetes, features, target, "Pima")

# ============================================================
# OUTPUT:
#
# UCI Diabetes Dataset Sample:
#    Glucose  BloodPressure  SkinThickness  Insulin        BMI  \
# 0       90             72             16      264  22.273511
# 1      162             61             34      143  41.814986
# 2      184             76             25      128  36.309833
# 3      119             83             20      230  27.258685
# 4      175            101             30       63  41.493982
#    DiabetesPedigreeFunction  Age  Outcome
# 0                  1.162896   79        0
# ...
#
# Pima Indians Diabetes Dataset Sample:
#    Glucose  BloodPressure  SkinThickness  Insulin        BMI  \
# 0       81             97             15      289  27.062801
# ...
#
# UCI Linear Regression (Predicting BMI using Glucose):
# R² Score: 0.0226
#
# Pima Linear Regression (Predicting BMI using Glucose):
# R² Score: 0.0048
#
# UCI Logistic Regression (Predicting Outcome using ['Glucose','BloodPressure','BMI','Age']):
# Accuracy Score: 0.2500
#
# Pima Logistic Regression (Predicting Outcome using ['Glucose','BloodPressure','BMI','Age']):
# Accuracy Score: 0.4000
#
# [Linear Regression scatter plots are generated and saved as PNG files]
# ============================================================

# RESULT:
# Linear Regression reveals the relationship between Glucose Level and BMI,
# while Logistic Regression predicts Diabetes Presence with varying accuracy.
# Differences in R² and accuracy scores indicate dataset variations.
