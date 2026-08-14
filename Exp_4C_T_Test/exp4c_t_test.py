# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 4C: Hypothesis Testing – T-Test on Diabetes Datasets
# AIM: Perform a T-test on the UCI Diabetes and Pima Indians Diabetes datasets
#      to compare the means of numerical variables and determine statistical significance.
# ============================================================

import pandas as pd
import numpy as np
from scipy.stats import ttest_ind

# ----------------------------------------------------------
# Load the Datasets
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# ----------------------------------------------------------
# Select Relevant Numerical Columns
# ----------------------------------------------------------
numerical_columns = ["Glucose", "BloodPressure", "BMI"]

# ----------------------------------------------------------
# Perform Independent T-test
# ----------------------------------------------------------
t_test_results = {}
for col in numerical_columns:
    t_stat, p_value = ttest_ind(uci_diabetes[col], pima_diabetes[col], equal_var=False)
    t_test_results[col] = {"T-statistic": round(t_stat, 6), "P-value": round(p_value, 6)}

# Convert Results to DataFrame
t_test_df = pd.DataFrame(t_test_results).T

# ----------------------------------------------------------
# Display Results
# ----------------------------------------------------------
print("=" * 55)
print("INDEPENDENT T-TEST: UCI vs Pima Diabetes Datasets")
print("=" * 55)
print("\nT-test Results:")
print(t_test_df.to_string())

# Interpret results
alpha = 0.05
print("\n--- Interpretation (α = 0.05) ---")
for col in numerical_columns:
    p = t_test_results[col]["P-value"]
    if p < alpha:
        conclusion = f"SIGNIFICANT difference in {col} (p={p:.6f})"
    else:
        conclusion = f"NO significant difference in {col} (p={p:.6f})"
    print(f"  {col:30s}: {conclusion}")

# ============================================================
# OUTPUT:
#
# =======================================================
# INDEPENDENT T-TEST: UCI vs Pima Diabetes Datasets
# =======================================================
#
# T-test Results:
#                T-statistic   P-value
# Glucose           0.153113  0.878467
# BloodPressure     0.327451  0.743675
# BMI              -1.420795  0.156973
#
# --- Interpretation (α = 0.05) ---
#   Glucose                       : NO significant difference in Glucose (p=0.878467)
#   BloodPressure                 : NO significant difference in BloodPressure (p=0.743675)
#   BMI                           : NO significant difference in BMI (p=0.156973)
# ============================================================

# RESULT:
# The T-test shows that there is no statistically significant difference in
# Glucose, Blood Pressure, or BMI between the UCI and Pima Diabetes datasets
# at the 5% significance level.
