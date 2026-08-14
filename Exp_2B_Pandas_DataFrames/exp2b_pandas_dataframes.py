# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 2B: Exploring Pandas DataFrame Operations
# AIM: Explore and perform various DataFrame operations using Pandas,
#      including loading datasets, data inspection, handling missing values,
#      transformations, filtering, grouping, sorting, and saving results.
# ============================================================

import pandas as pd

# ----------------------------------------------------------
# Load dataset into a DataFrame
# ----------------------------------------------------------
df = pd.read_csv('data.csv')   # Replace with actual dataset file

# ----------------------------------------------------------
# Display first and last few rows
# ----------------------------------------------------------
print("First 5 rows:\n", df.head())
print("Last 5 rows:\n", df.tail())

# ----------------------------------------------------------
# Check data types and general info
# ----------------------------------------------------------
df.info()

# ----------------------------------------------------------
# Summary statistics
# ----------------------------------------------------------
print("Summary statistics:\n", df.describe())

# ----------------------------------------------------------
# Handle missing values
# ----------------------------------------------------------
df.fillna(df.mean(numeric_only=True), inplace=True)

# ----------------------------------------------------------
# Create a new column
# ----------------------------------------------------------
df['new_column'] = df['Rating'] * 2

# ----------------------------------------------------------
# Create a Series and perform operations
# ----------------------------------------------------------
series = df['Rating']
print("Series addition:", series + 10)

# ----------------------------------------------------------
# Filter rows based on conditions
# ----------------------------------------------------------
filtered_df = df[(df['Rating'] > 4.0) & (df['Reviews'].astype(str).str.len() < 6)]
print("Filtered DataFrame:\n", filtered_df.head())

# ----------------------------------------------------------
# Grouping and aggregation
# ----------------------------------------------------------
grouped = df.groupby('Category')['Rating'].mean()
print("Grouped mean:\n", grouped.head())

# ----------------------------------------------------------
# Sorting
# ----------------------------------------------------------
df_sorted = df.sort_values(by='Rating', ascending=False)
print("Sorted DataFrame:\n", df_sorted.head())

# ----------------------------------------------------------
# Boolean masking
# ----------------------------------------------------------
masked_df = df[df['Rating'] > df['Rating'].median()]
print("Masked DataFrame:\n", masked_df.head())

# ----------------------------------------------------------
# Remove duplicates and drop missing values
# ----------------------------------------------------------
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# ----------------------------------------------------------
# Create a new DataFrame with selected columns
# ----------------------------------------------------------
subset_df = df[['App', 'Category', 'Rating']]

# ----------------------------------------------------------
# Save the new DataFrame to a CSV file
# ----------------------------------------------------------
subset_df.to_csv('filtered_data.csv', index=False)

# ----------------------------------------------------------
# Compute summary statistics
# ----------------------------------------------------------
print("Total Rating Sum:", df['Rating'].sum())
print("Mean Rating:", df['Rating'].mean())
print("Standard Deviation:", df['Rating'].std())

# ============================================================
# OUTPUT (using Google Play Store dataset):
#
# First 5 rows:
#                                             App         Category  Rating
# 0  Photo Editor & Candy Camera & Grid & ScrapBook  ART_AND_DESIGN     4.1
# 1                           Coloring book moana   ART_AND_DESIGN     3.9
# 2  U Launcher Lite – FREE Live Cool Themes, Hide  ART_AND_DESIGN     4.7
# 3                       Sketch - Draw & Paint    ART_AND_DESIGN     4.5
# 4          Pixel Draw - Number Art Coloring Book  ART_AND_DESIGN     4.3
#
# RangeIndex: 10841 entries, 0 to 10840
# Data columns (total 13 columns):
#  #   Column          Non-Null Count  Dtype
# ---  ------          --------------  -----
#  0   App             10841 non-null  object
#  1   Category        10841 non-null  object
#  2   Rating          9367 non-null   float64
# ...
# dtypes: float64(1), object(12)
# memory usage: 1.1+ MB
#
# Summary statistics:
#           Rating
# count   9367.000000
# mean       4.193338
# std        0.537431
# min        1.000000
# 25%        4.000000
# 50%        4.300000
# 75%        4.500000
# max       19.000000
# ============================================================

# RESULT:
# The experiment successfully demonstrated various Pandas operations, including
# loading and inspecting data, handling missing values, transformations, filtering,
# grouping, sorting, and exporting data.
# The output verified the correctness of each operation performed.
