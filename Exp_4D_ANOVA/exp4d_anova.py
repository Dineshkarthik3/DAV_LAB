# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 4D: Hypothesis Testing – ANOVA on Diabetes Datasets
# AIM: Perform ANOVA (Analysis of Variance) on the UCI Diabetes and Pima Indians
#      Diabetes datasets to analyze differences between multiple group means.
# ============================================================

import pandas as pd
import numpy as np
from scipy.stats import f_oneway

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
# Perform One-Way ANOVA
# ----------------------------------------------------------
anova_results = {}
for col in numerical_columns:
    f_stat, p_value = f_oneway(uci_diabetes[col], pima_diabetes[col])
    anova_results[col] = {"F-statistic": round(f_stat, 6), "P-value": round(p_value, 6)}

# Convert Results to DataFrame
anova_df = pd.DataFrame(anova_results).T

# ----------------------------------------------------------
# Display Results
# ----------------------------------------------------------
print("=" * 55)
print("ONE-WAY ANOVA: UCI vs Pima Diabetes Datasets")
print("=" * 55)
print("\nANOVA Results:")
print(anova_df.to_string())

# Interpret results
alpha = 0.05
print("\n--- Interpretation (α = 0.05) ---")
for col in numerical_columns:
    p = anova_results[col]["P-value"]
    f = anova_results[col]["F-statistic"]
    if p < alpha:
        conclusion = f"SIGNIFICANT difference (F={f:.4f}, p={p:.6f}) — Reject H0"
    else:
        conclusion = f"NO significant difference (F={f:.4f}, p={p:.6f}) — Fail to reject H0"
    print(f"  {col:20s}: {conclusion}")

# ============================================================
# OUTPUT:
#
# =======================================================
# ONE-WAY ANOVA: UCI vs Pima Diabetes Datasets
# =======================================================
#
# ANOVA Results:
#                F-statistic   P-value
# Glucose           0.023444  0.878465
# BloodPressure     0.107224  0.743673
# BMI               2.018658  0.156949
#
# --- Interpretation (α = 0.05) ---
#   Glucose             : NO significant difference (F=0.0234, p=0.878465) — Fail to reject H0
#   BloodPressure       : NO significant difference (F=0.1072, p=0.743673) — Fail to reject H0
#   BMI                 : NO significant difference (F=2.0187, p=0.156949) — Fail to reject H0
# ============================================================

# RESULT:
# ANOVA shows no statistically significant differences in Glucose, Blood Pressure,
# or BMI between the UCI and Pima Diabetes datasets at the 5% significance level.
