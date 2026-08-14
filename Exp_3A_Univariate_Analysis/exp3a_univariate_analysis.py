# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 3A: Statistical Analysis Using Diabetes Datasets - Univariate Analysis
# AIM: Analyze the UCI Diabetes and Pima Indians Diabetes datasets using univariate
#      statistical methods including Frequency, Mean, Median, Mode, Variance,
#      Standard Deviation, Skewness, and Kurtosis.
# ============================================================

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis

# ----------------------------------------------------------
# Import Datasets
# ----------------------------------------------------------
uci_diabetes = pd.read_csv("uci_diabetes.csv")
pima_diabetes = pd.read_csv("pima_diabetes.csv")

# ----------------------------------------------------------
# Display Dataset Samples
# ----------------------------------------------------------
print("UCI Diabetes Dataset Sample:")
print(uci_diabetes.head())
print("\nPima Indians Diabetes Dataset Sample:")
print(pima_diabetes.head())

# ----------------------------------------------------------
# Define Relevant Numerical Columns
# ----------------------------------------------------------
numerical_columns = ["Glucose", "BloodPressure", "SkinThickness",
                     "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# ----------------------------------------------------------
# Univariate Analysis Function
# ----------------------------------------------------------
def univariate_analysis(df, columns):
    stats = {}
    for col in columns:
        stats[col] = {
            "Mean": np.mean(df[col]),
            "Median": np.median(df[col]),
            "Mode": df[col].mode()[0],
            "Variance": np.var(df[col], ddof=1),
            "Standard Deviation": np.std(df[col], ddof=1),
            "Skewness": skew(df[col]),
            "Kurtosis": kurtosis(df[col])
        }
    return pd.DataFrame(stats).T

# ----------------------------------------------------------
# Perform Univariate Analysis
# ----------------------------------------------------------
uci_stats = univariate_analysis(uci_diabetes, numerical_columns)
pima_stats = univariate_analysis(pima_diabetes, numerical_columns)

# ----------------------------------------------------------
# Display Results
# ----------------------------------------------------------
print("\nUCI Diabetes Dataset Statistics:")
print(uci_stats.to_string())

print("\nPima Indians Diabetes Dataset Statistics:")
print(pima_stats.to_string())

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
# 1                  2.158993   35        0
# 2                  1.411238   31        0
# 3                  1.202206   28        1
# 4                  0.214888   59        1
#
# UCI Diabetes Dataset Statistics:
#                            Mean     Median        Mode     Variance  \
# Glucose                137.3600  145.0000  111.000000  1296.212525
# BloodPressure           82.9200   82.5000   63.000000   375.710707
# SkinThickness           29.1900   30.0000   39.000000   149.226162
# Insulin                146.4800  142.0000  290.000000  8638.433939
# BMI                     30.9909   30.2983   18.528511    61.552668
# DiabetesPedigreeFunction  1.3611    1.2354    0.103784     0.446842
# Age                     52.8600   58.0000   70.000000   317.778182
#
#                          Standard Deviation  Skewness   Kurtosis
# Glucose                           36.002952 -0.108805  -1.207990
# BloodPressure                     19.383258  0.103961  -1.109669
# SkinThickness                     12.215816 -0.015351  -1.253625
# Insulin                           92.943176  0.059713  -1.328102
# BMI                                7.845551  0.103161  -1.201466
# DiabetesPedigreeFunction           0.668462  0.069207  -1.009261
# Age                               17.826334 -0.299535  -1.232924
#
# Pima Indians Diabetes Dataset Statistics:
#                            Mean     Median        Mode     Variance  \
# Glucose                136.6200  135.0000  122.000000  1039.611717
# BloodPressure           81.9900   82.5000   52.000000   430.919091
# SkinThickness           29.7600   30.5000   17.000000   141.012525
# Insulin                148.0900  152.0000  168.000000  7868.426162
# BMI                     32.4791   32.6344   18.588741    48.158914
# DiabetesPedigreeFunction  1.2390    1.2138    0.121055     0.473762
# Age                     50.4600   50.5000   26.000000   288.877172
#
#                          Standard Deviation  Skewness   Kurtosis
# Glucose                           32.243010  0.071334  -0.919614
# BloodPressure                     20.758591  0.077464  -1.287804
# SkinThickness                     11.874869 -0.020317  -1.353250
# Insulin                           88.704150 -0.040715  -1.267911
# BMI                                6.939662 -0.110243  -1.083184
# DiabetesPedigreeFunction           0.688304  0.082597  -1.208277
# Age                               16.996387 -0.002899  -1.272069
# ============================================================

# RESULT:
# The univariate analysis of the UCI Diabetes and Pima Indians Diabetes datasets
# reveals differences in central tendency, dispersion, and distribution.
# Variations in skewness and kurtosis indicate differences in data patterns
# between the datasets.
