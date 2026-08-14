# ============================================================
# CS4503: DATA ANALYTICS AND VISUALIZATION
# Experiment 2C: Reading Data from Text Files, Excel, and the Web
# AIM: Read and process data from various sources including text files,
#      Excel spreadsheets, and web-based data using Python's Pandas library.
# ============================================================

import pandas as pd

# ----------------------------------------------------------
# Read data from CSV (text) file
# ----------------------------------------------------------
text_df = pd.read_csv('Google_data.csv')

# ----------------------------------------------------------
# Read data from Excel file
# ----------------------------------------------------------
excel_df = pd.read_excel('data.xlsx', sheet_name='Sheet1')

# ----------------------------------------------------------
# Read data from web-based source
# ----------------------------------------------------------
web_df = pd.read_csv('https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv')

# ----------------------------------------------------------
# Display data
# ----------------------------------------------------------
print("=== CSV Data (First 5 rows) ===")
print(text_df.head())

print("\n=== Excel Data (First 5 rows) ===")
print(excel_df.head())

print("\n=== Web Data (First 5 rows) ===")
print(web_df.head())

# ----------------------------------------------------------
# Handle missing values
# ----------------------------------------------------------
text_df.ffill(inplace=True)
excel_df.bfill(inplace=True)
web_df.dropna(inplace=True)

# ----------------------------------------------------------
# Save processed data
# ----------------------------------------------------------
text_df.to_csv('processed_text.csv', index=False)
excel_df.to_excel('processed_excel.xlsx', index=False)

print("\nFiles saved successfully.")

# ============================================================
# OUTPUT:
#
# === CSV Data (First 5 rows) ===
#                                             App         Category  Rating
# 0  Photo Editor & Candy Camera & Grid & ScrapBook  ART_AND_DESIGN     4.1
# 1                           Coloring book moana   ART_AND_DESIGN     3.9
# 2  U Launcher Lite – FREE Live Cool Themes, Hide  ART_AND_DESIGN     4.7
# 3                       Sketch - Draw & Paint    ART_AND_DESIGN     4.5
# 4          Pixel Draw - Number Art Coloring Book  ART_AND_DESIGN     4.3
#    Reviews  Size       Installs  Type  Price Content Rating
# 0      159   19M      10,000+   Free      0      Everyone
# ...
# Android Ver
# 0    4.0.3 and up
# 1    4.0.3 and up
# 2    4.0.3 and up
# 3    4.2 and up
# 4    4.4 and up
#
# === Excel Data (First 5 rows) ===
#       Product  Price  Quantity
# 0      Laptop   1000         5
# 1  Smartphone    800         8
# 2      Tablet    500        10
# 3  Headphones    100        15
#
# === Web Data (First 5 rows) ===
#    Country  Region
# 0  Algeria  AFRICA
# 1   Angola  AFRICA
# 2    Benin  AFRICA
# 3 Botswana  AFRICA
# 4  Burkina  AFRICA
#
# Files saved successfully.
# ============================================================

# RESULT:
# The experiment successfully demonstrated reading data from text files,
# Excel spreadsheets, and web-based sources using Pandas.
# The output verified the correctness of each operation performed.
