# CS4503: Data Analytics and Visualization – Lab Experiments

**Institution:** Chennai Institute of Technology (Autonomous)

---

## Repository Structure

Each experiment is organized in its own folder named `Exp_<Number>_<Topic>`.
Every folder contains a single Python file with:
- The **aim and theory** as comments
- The full **executable code**
- The **expected output** embedded as comments at the bottom

---

## Experiment Index

| Folder | Experiment | Topic |
|--------|-----------|-------|
| `Exp_1_Installation_and_Exploration` | Exp 1 | Install & explore NumPy, SciPy, Jupyter, Statsmodels, Pandas, Matplotlib, Seaborn, Plotly, Bokeh |
| `Exp_2A_NumPy_Arrays` | Exp 2A | Working with NumPy arrays |
| `Exp_2B_Pandas_DataFrames` | Exp 2B | Working with Pandas DataFrames |
| `Exp_2C_Reading_Data` | Exp 2C | Reading data from text files, Excel, and the web |
| `Exp_2D_Iris_Descriptive_Analytics` | Exp 2D | Exploring descriptive analytics using the Iris dataset |
| `Exp_3A_Univariate_Analysis` | Exp 3A | Univariate statistical analysis on Diabetes datasets |
| `Exp_3B_Bivariate_Analysis` | Exp 3B | Bivariate analysis – Linear & Logistic Regression |
| `Exp_3C_Multiple_Regression` | Exp 3C | Multiple Regression analysis |
| `Exp_3D_Comparison_Analysis` | Exp 3D | Comparison of analysis results between UCI & Pima datasets |
| `Exp_4A_Normal_Curves` | Exp 4A | Data visualization – Normal curves |
| `Exp_4B_Z_Test` | Exp 4B | Hypothesis testing – Z-test |
| `Exp_4C_T_Test` | Exp 4C | Hypothesis testing – T-test |
| `Exp_4D_ANOVA` | Exp 4D | Hypothesis testing – ANOVA |
| `Exp_5A_Linear_Model_Building` | Exp 5A | Building and validating Linear Regression models |
| `Exp_5B_Logistic_Model_Building` | Exp 5B | Building and validating Logistic Regression models |
| `Exp_5C_Time_Series_Analysis` | Exp 5C | Time Series Analysis with ARIMA forecasting |

---

## Requirements

```bash
pip install numpy scipy jupyter statsmodels pandas matplotlib seaborn plotly bokeh scikit-learn
```

**Python Version:** 3.13.2  
**Jupyter Notebook Version:** 7.3.2

---

## Datasets Required

The following CSV files must be placed in the respective experiment folders before running:

| Dataset File | Used In |
|---|---|
| `data.csv` | Exp 2B (Google Play Store dataset) |
| `Google_data.csv` | Exp 2C |
| `data.xlsx` | Exp 2C |
| `iris_dataset.csv` | Exp 2D |
| `uci_diabetes.csv` | Exp 3A, 3B, 3C, 3D, 4A, 4B, 4C, 4D, 5A, 5B |
| `pima_diabetes.csv` | Exp 3A, 3B, 3C, 3D, 4C, 4D, 5A, 5B |
| `diabetes9.csv` | Exp 5C (Pima Indians Diabetes – full 768 rows) |

---

## How to Run

```bash
# Navigate to any experiment folder
cd Exp_2A_NumPy_Arrays

# Run directly with Python
python exp2a_numpy_arrays.py

# OR open in Jupyter Notebook
jupyter notebook
```

---

## Notes

- All output plots are saved as PNG files in the same experiment folder.
- Expected output for each script is documented in the comments at the bottom of each `.py` file.
- For experiments requiring datasets, download from [UCI Machine Learning Repository](https://archive.ics.uci.edu/).
