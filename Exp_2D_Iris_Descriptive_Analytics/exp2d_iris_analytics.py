# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 2D: Exploring Descriptive Analytics Using the Iris Dataset
# AIM: Explore descriptive analytics using the Iris dataset with
#      Python's Pandas and Seaborn libraries.
# ============================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# Load dataset
# ----------------------------------------------------------
df = pd.read_csv('iris_dataset.csv')

# ----------------------------------------------------------
# Display basic information and summary statistics
# ----------------------------------------------------------
print("Basic Information:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# ----------------------------------------------------------
# Perform univariate analysis - species count
# ----------------------------------------------------------
print("\nSpecies Count:")
print(df['species'].value_counts())

# ----------------------------------------------------------
# Visualize data distributions using histograms
# ----------------------------------------------------------
df.hist(figsize=(8, 6), edgecolor='black')
plt.suptitle('Feature Distributions')
plt.tight_layout()
plt.savefig('output_feature_distributions.png', dpi=100)
plt.show()
print("Histogram saved as 'output_feature_distributions.png'")

# ----------------------------------------------------------
# Boxplot for Sepal Length
# ----------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='species', y='sepal length (cm)')
plt.title('Sepal Length Comparison')
plt.savefig('output_sepal_length_boxplot.png', dpi=100)
plt.show()
print("Boxplot saved as 'output_sepal_length_boxplot.png'")

# ----------------------------------------------------------
# Pairplot to analyze feature relationships
# ----------------------------------------------------------
pair_plot = sns.pairplot(df, hue='species')
pair_plot.savefig('output_pairplot.png', dpi=80)
plt.show()
print("Pairplot saved as 'output_pairplot.png'")

# ============================================================
# OUTPUT:
#
# Basic Information:
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 150 entries, 0 to 149
# Data columns (total 5 columns):
#  #   Column             Non-Null Count  Dtype
# ---  ------             --------------  -----
#  0   sepal length (cm)  150 non-null    float64
#  1   sepal width (cm)   150 non-null    float64
#  2   petal length (cm)  150 non-null    float64
#  3   petal width (cm)   150 non-null    float64
#  4   species            150 non-null    object
# dtypes: float64(4), object(1)
# memory usage: 6.0+ KB
# None
#
# Summary Statistics:
#        sepal length (cm)  sepal width (cm)  petal length (cm)
# count         150.000000        150.000000         150.000000
# mean            5.843333          3.057333           3.758000
# std             0.828066          0.435866           1.765298
# min             4.300000          2.000000           1.000000
# 25%             5.100000          2.800000           1.600000
# 50%             5.800000          3.000000           4.350000
# 75%             6.400000          3.300000           5.100000
# max             7.900000          4.400000           6.900000
#
#        petal width (cm)
# count        150.000000
# mean           1.199333
# std            0.762238
# min            0.100000
# 25%            0.300000
# 50%            1.300000
# 75%            1.800000
# max            2.500000
#
# Species Count:
# species
# setosa        50
# versicolor    50
# virginica     50
# Name: count, dtype: int64
#
# [Histogram, Boxplot, and Pairplot charts are generated and saved as PNG files]
# ============================================================

# RESULT:
# The experiment successfully demonstrated descriptive analytics on the Iris dataset
# using Pandas and Seaborn, providing insights into feature distributions and
# species differentiation.
