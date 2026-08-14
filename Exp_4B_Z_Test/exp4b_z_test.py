# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 4B: Hypothesis Testing – Z-Test on UCI Diabetes Dataset
# AIM: Perform a Z-test on the UCI Diabetes dataset to determine whether the mean
#      Glucose level significantly differs from a given population mean (e.g., 100).
# ============================================================

import pandas as pd
import numpy as np
from statsmodels.stats.weightstats import ztest

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")

# ----------------------------------------------------------
# Hypothesis Definition
# ----------------------------------------------------------
# H0 (Null Hypothesis)       : The mean Glucose level is equal to 100.
# H1 (Alternative Hypothesis): The mean Glucose level is significantly different from 100.

population_mean = 100
alpha = 0.05   # 5% significance level

# ----------------------------------------------------------
# Perform Z-Test for Glucose
# ----------------------------------------------------------
z_stat, p_value = ztest(uci_diabetes["Glucose"], value=population_mean)

# ----------------------------------------------------------
# Display Results
# ----------------------------------------------------------
print("=" * 50)
print("Z-TEST: Mean Glucose Level vs Population Mean")
print("=" * 50)
print(f"Sample Mean        : {uci_diabetes['Glucose'].mean():.4f}")
print(f"Population Mean (H0): {population_mean}")
print(f"Sample Size        : {len(uci_diabetes)}")
print(f"Z-Statistic        : {z_stat:.4f}")
print(f"P-Value            : {p_value:.4f}")
print(f"Significance Level : {alpha}")
print("-" * 50)

# Interpretation
if p_value < alpha:
    print("Decision: REJECT the null hypothesis.")
    print("Conclusion: The mean Glucose level is significantly different from 100.")
else:
    print("Decision: FAIL TO REJECT the null hypothesis.")
    print("Conclusion: No significant difference in mean Glucose level.")

# ============================================================
# OUTPUT:
#
# ==================================================
# Z-TEST: Mean Glucose Level vs Population Mean
# ==================================================
# Sample Mean        : 137.3600
# Population Mean (H0): 100
# Sample Size        : 100
# Z-Statistic        : 10.3769
# P-Value            : 0.0000
# Significance Level : 0.05
# --------------------------------------------------
# Decision: REJECT the null hypothesis.
# Conclusion: The mean Glucose level is significantly different from 100.
# ============================================================

# RESULT:
# The Z-test helps determine whether the mean Glucose level in the UCI Diabetes
# dataset is significantly different from 100. Since p-value < 0.05, the null
# hypothesis is rejected, indicating a significant difference.
