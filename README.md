# Heart Disease UCI — EDA, Missing Value Imputation & Analysis

## File Structure
```
heart_disease_eda/
├── data/
│   ├── raw/
│   │   └── Heart_disease_UCI_locf.csv          # original uploaded file, untouched
│   └── processed/
│       ├── Heart_disease_UCI_imputed_FINAL.csv # recommended final dataset (mode-imputed)
│       ├── Heart_disease_UCI_imputed_mean.csv  # variant: all NAs filled with mean
│       ├── Heart_disease_UCI_imputed_median.csv# variant: all NAs filled with median
│       └── Heart_disease_UCI_imputed_mode.csv  # variant: all NAs filled with mode
├── src/
│   └── eda_pipeline.py                          # standalone script, run end-to-end
├── notebook/
│   └── heart_disease_eda.ipynb                  # same pipeline, cell-by-cell w/ explanations
├── outputs/
│   ├── figures/                                 # all PNG plots (distributions, boxplots,
│   │                                             #   target breakdowns, imputation comparison,
│   │                                             #   correlation heatmap)
│   └── reports/
│       ├── summary_stats_BEFORE_imputation.csv
│       ├── summary_stats_AFTER_imputation.csv
│       ├── missing_value_report.csv
│       ├── imputation_strategy_comparison.csv   # fill value used per column per strategy
│       └── before_after_comparison.csv
└── README.md
```

## How to run

### Option 1: Automatic Setup via Virtual Environment (Recommended)
```bash
# Automated setup (creates .venv, installs requirements & registers Jupyter kernel)
python setup_venv.py
```
Or on Windows:
```cmd
setup_venv.bat
```

### Option 2: Manual venv Setup
```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
# Windows CMD:
.venv\Scripts\activate.bat
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Run pipeline
python eda_pipeline.py
# or
python heart_disease_eda/src/eda_pipeline.py
```

### Option 3: Jupyter Notebook
Open `heart_disease_eda/notebook/heart_disease_eda.ipynb` or `heart_disease_eda.ipynb` in Jupyter and select the **Python (heart-disease-eda venv)** kernel.

## Dataset
303 rows, 14 columns (UCI Cleveland Heart Disease dataset — `age, sex, cp, trestbps, chol, fbs,
restecg, thalach, exang, oldpeak, slope, ca, thal, target`).

## Missing values found
| column | missing | % of data |
|--------|---------|-----------|
| ca     | 4       | 1.32%     |
| thal   | 2       | 0.66%     |

All other 12 columns are complete.

## Imputation decision
`ca` and `thal` are **categorical/discrete-coded** columns, not continuous measurements:
- `ca` = number of major vessels colored by flourosopy (integer 0–3)
- `thal` = thalassemia test result code (3 = normal, 6 = fixed defect, 7 = reversible defect)

As requested, all three strategies (mean, median, mode) were computed and saved for comparison. Mean
imputation creates an invalid, non-existent category (e.g. `ca = 0.672`), so it should not be used
for downstream modeling. **The final recommended dataset uses mode imputation**, the statistically
correct approach for categorical variables. Because missingness is only ~1–2% of the data, the
shift in overall statistics after imputation is small — see `outputs/reports/before_after_comparison.csv`.

## Notes / assumptions made explicit
- Column roles (continuous vs categorical) were inferred from the standard UCI Cleveland heart-disease
  schema, since the CSV has no data dictionary attached. If any of these are wrong for your specific
  copy of the data, let me know and I'll adjust the script.
- No rows were dropped — every row is retained in the final dataset via imputation, per your request.
