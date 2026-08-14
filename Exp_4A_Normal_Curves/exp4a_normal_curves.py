# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 4A: Data Visualization – Normal Curves on UCI Diabetes Dataset
# AIM: Visualize the distribution of key numerical attributes in the UCI Diabetes
#      dataset using normal curves.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm

# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")

# ----------------------------------------------------------
# Plot Normal Curves for Glucose and BMI
# ----------------------------------------------------------
plt.figure(figsize=(12, 5))

# Normal Curve for Glucose
plt.subplot(1, 2, 1)
sns.histplot(uci_diabetes["Glucose"], kde=True, stat="density", linewidth=0, color='steelblue')
x = np.linspace(uci_diabetes["Glucose"].min(), uci_diabetes["Glucose"].max(), 100)
plt.plot(x, norm.pdf(x, uci_diabetes["Glucose"].mean(), uci_diabetes["Glucose"].std()),
         'r', linewidth=2, label="Normal Curve")
plt.title("Normal Curve - Glucose")
plt.xlabel("Glucose Level")
plt.ylabel("Density")
plt.legend()

# Normal Curve for BMI
plt.subplot(1, 2, 2)
sns.histplot(uci_diabetes["BMI"], kde=True, stat="density", linewidth=0, color='coral')
x = np.linspace(uci_diabetes["BMI"].min(), uci_diabetes["BMI"].max(), 100)
plt.plot(x, norm.pdf(x, uci_diabetes["BMI"].mean(), uci_diabetes["BMI"].std()),
         'r', linewidth=2, label="Normal Curve")
plt.title("Normal Curve - BMI")
plt.xlabel("BMI")
plt.ylabel("Density")
plt.legend()

plt.tight_layout()
plt.savefig("output_normal_curves.png", dpi=100)
plt.show()
print("Normal curves plot saved as 'output_normal_curves.png'")

# ----------------------------------------------------------
# Print distribution parameters
# ----------------------------------------------------------
print("\nGlucose Distribution Parameters:")
print(f"  Mean   : {uci_diabetes['Glucose'].mean():.4f}")
print(f"  Std Dev: {uci_diabetes['Glucose'].std():.4f}")

print("\nBMI Distribution Parameters:")
print(f"  Mean   : {uci_diabetes['BMI'].mean():.4f}")
print(f"  Std Dev: {uci_diabetes['BMI'].std():.4f}")

# ============================================================
# OUTPUT:
#
# Normal curves plot saved as 'output_normal_curves.png'
#
# Glucose Distribution Parameters:
#   Mean   : 137.3600
#   Std Dev: 36.3660
#
# BMI Distribution Parameters:
#   Mean   : 30.9909
#   Std Dev: 7.9257
#
# [Two-panel figure showing:
#  Left:  Histogram + KDE + Normal PDF overlay for Glucose
#  Right: Histogram + KDE + Normal PDF overlay for BMI
#  Both plots show near-bell-shaped distributions with slight skewness]
# ============================================================

# RESULT:
# The normal curves show the distribution of Glucose and BMI,
# indicating data spread and skewness.
