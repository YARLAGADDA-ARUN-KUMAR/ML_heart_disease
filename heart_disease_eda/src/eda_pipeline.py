"""
Heart Disease UCI Dataset — Full EDA, Missing-Value Imputation & Comparative Analysis
=======================================================================================
What this script does:
  1. Loads the raw dataset and computes descriptive statistics (mean, median, mode,
     std, min, max, range, skewness, kurtosis) for every column — BEFORE imputation.
  2. Detects and quantifies missing values in every column.
  3. Imputes missing values in the affected columns ('ca', 'thal') using THREE
     strategies — mean, median, mode — and compares how each strategy shifts the
     distribution. A final "recommended" dataset is produced using MODE imputation
     (both columns are categorical/discrete codes, so mode is the statistically
     correct choice — mean/median can produce non-existent category values).
  4. Recomputes descriptive statistics on the final imputed dataset and produces a
     BEFORE vs AFTER comparison table.
  5. Generates a full visual EDA for every column:
       - distribution plot (histogram for continuous / count plot for categorical)
       - boxplot (continuous columns, outlier detection)
       - target-wise breakdown (disease=1 vs no-disease=0) for every column
       - missing-value-specific: before/after imputation comparison for ca & thal
       - correlation heatmap of the full imputed dataset
  6. Saves all statistics as CSV reports and all plots as PNG figures.

Run:
    python src/eda_pipeline.py
(run from the project root — heart_disease_eda/)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------------------
# 0. CONFIG / PATHS
# ---------------------------------------------------------------------------
def _find_project_root():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(script_dir, "data", "raw", "Heart_disease_UCI_locf.csv")):
        return script_dir
    parent_dir = os.path.dirname(script_dir)
    if os.path.exists(os.path.join(parent_dir, "data", "raw", "Heart_disease_UCI_locf.csv")):
        return parent_dir
    sub_dir = os.path.join(script_dir, "heart_disease_eda")
    if os.path.exists(os.path.join(sub_dir, "data", "raw", "Heart_disease_UCI_locf.csv")):
        return sub_dir
    return script_dir

ROOT = _find_project_root()
RAW_PATH = os.path.join(ROOT, "data", "raw", "Heart_disease_UCI_locf.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
REPORT_DIR = os.path.join(ROOT, "outputs", "reports")

for d in [PROCESSED_DIR, FIG_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110

# Column classification (based on UCI Cleveland heart-disease dataset schema)
CONTINUOUS_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "target"]
TARGET_COL = "target"

COLUMN_MEANING = {
    "age": "Age (years)",
    "sex": "Sex (1=male, 0=female)",
    "cp": "Chest pain type (1-4)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1=true,0=false)",
    "restecg": "Resting ECG results (0-2)",
    "thalach": "Max heart rate achieved",
    "exang": "Exercise induced angina (1=yes,0=no)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment (1-3)",
    "ca": "Number of major vessels colored by flourosopy (0-3)",
    "thal": "Thalassemia (3=normal,6=fixed defect,7=reversible defect)",
    "target": "Diagnosis of heart disease (0=absent, 1=present)",
}


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
def load_data(path=RAW_PATH):
    df = pd.read_csv(path)
    return df


# ---------------------------------------------------------------------------
# 2. DESCRIPTIVE STATISTICS
# ---------------------------------------------------------------------------
def describe_column(series: pd.Series) -> dict:
    """Full descriptive stats for a single column, robust to NaNs."""
    clean = series.dropna()
    mode_vals = clean.mode()
    mode_val = mode_vals.iloc[0] if not mode_vals.empty else np.nan
    return {
        "count": clean.shape[0],
        "missing": series.isna().sum(),
        "mean": clean.mean(),
        "median": clean.median(),
        "mode": mode_val,
        "std": clean.std(),
        "var": clean.var(),
        "min": clean.min(),
        "max": clean.max(),
        "range": clean.max() - clean.min() if not clean.empty else np.nan,
        "skewness": stats.skew(clean) if clean.shape[0] > 2 else np.nan,
        "kurtosis": stats.kurtosis(clean) if clean.shape[0] > 2 else np.nan,
        "q1_25%": clean.quantile(0.25),
        "q3_75%": clean.quantile(0.75),
        "iqr": clean.quantile(0.75) - clean.quantile(0.25),
    }


def full_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({col: describe_column(df[col]) for col in df.columns}).T


# ---------------------------------------------------------------------------
# 3. MISSING VALUE ANALYSIS
# ---------------------------------------------------------------------------
def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    miss_count = df.isna().sum()
    miss_pct = (miss_count / len(df)) * 100
    report = pd.DataFrame({"missing_count": miss_count, "missing_pct": miss_pct.round(2)})
    return report[report["missing_count"] > 0].sort_values("missing_count", ascending=False)


# ---------------------------------------------------------------------------
# 4. IMPUTATION — mean / median / mode, compared, then final mode-based fill
# ---------------------------------------------------------------------------
def impute_all_strategies(df: pd.DataFrame, cols_with_na):
    """
    Returns:
      variants: dict of {strategy_name: DataFrame} — full dataset imputed with
                 that single strategy applied to ALL columns_with_na
      final_df: DataFrame — recommended final dataset (mode imputation, since
                 ca/thal are categorical/discrete codes, not continuous measures)
      compare_table: per-column, per-strategy fill value used
    """
    variants = {}
    compare_rows = []

    for strategy in ["mean", "median", "mode"]:
        temp = df.copy()
        for col in cols_with_na:
            if strategy == "mean":
                fill_val = temp[col].mean()
            elif strategy == "median":
                fill_val = temp[col].median()
            else:  # mode
                fill_val = temp[col].mode().iloc[0]
            temp[col] = temp[col].fillna(fill_val)
            compare_rows.append({"column": col, "strategy": strategy, "fill_value": fill_val})
        variants[strategy] = temp

    compare_table = pd.DataFrame(compare_rows)
    final_df = variants["mode"].copy()  # categorical columns -> mode is correct choice
    return variants, final_df, compare_table


# ---------------------------------------------------------------------------
# 5. VISUALIZATIONS
# ---------------------------------------------------------------------------
def plot_distribution(df, col, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    if col in CONTINUOUS_COLS:
        sns.histplot(df[col], kde=True, ax=ax, color="#4C72B0")
        ax.axvline(df[col].mean(), color="red", linestyle="--", label=f"mean={df[col].mean():.1f}")
        ax.axvline(df[col].median(), color="green", linestyle="--", label=f"median={df[col].median():.1f}")
        ax.legend()
    else:
        order = sorted(df[col].dropna().unique())
        sns.countplot(x=df[col], ax=ax, order=order, color="#4C72B0")
    ax.set_title(f"Distribution: {COLUMN_MEANING.get(col, col)}")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_boxplot(df, col, save_path):
    fig, ax = plt.subplots(figsize=(4, 5))
    sns.boxplot(y=df[col], ax=ax, color="#DD8452")
    ax.set_title(f"Boxplot: {col}")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_target_breakdown(df, col, save_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    if col in CONTINUOUS_COLS:
        sns.violinplot(x=TARGET_COL, y=col, data=df, ax=ax, hue=TARGET_COL, palette="Set2", legend=False)
    else:
        sns.countplot(x=col, hue=TARGET_COL, data=df, ax=ax, palette="Set2")
    ax.set_title(f"{col} vs target (0=no disease, 1=disease)")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_imputation_comparison(df_before, variants, col, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    titles = ["Original (NaN dropped)", "Mean-imputed", "Median-imputed", "Mode-imputed"]
    data_sources = [df_before[col].dropna(), variants["mean"][col], variants["median"][col], variants["mode"][col]]
    for ax, data, title in zip(axes, data_sources, titles):
        order = sorted(pd.Series(data).unique())
        sns.countplot(x=data, ax=ax, order=order, color="#55A868")
        ax.set_title(title)
        ax.set_xlabel(col)
    fig.suptitle(f"Imputation strategy comparison: '{col}'")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_correlation_heatmap(df, save_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation Heatmap (post-imputation, full dataset)")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("STEP 1: Loading data")
    df_raw = load_data()
    print(f"Shape: {df_raw.shape}")

    print("\nSTEP 2: Descriptive statistics BEFORE imputation")
    summary_before = full_summary(df_raw)
    summary_before.to_csv(os.path.join(REPORT_DIR, "summary_stats_BEFORE_imputation.csv"))
    print(summary_before.round(3))

    print("\nSTEP 3: Missing value report")
    miss_report = missing_value_report(df_raw)
    miss_report.to_csv(os.path.join(REPORT_DIR, "missing_value_report.csv"))
    print(miss_report)
    cols_with_na = miss_report.index.tolist()

    print("\nSTEP 4: Imputing with mean / median / mode (comparison) — final = mode")
    variants, df_final, compare_table = impute_all_strategies(df_raw, cols_with_na)
    compare_table.to_csv(os.path.join(REPORT_DIR, "imputation_strategy_comparison.csv"), index=False)
    print(compare_table)
    df_final.to_csv(os.path.join(PROCESSED_DIR, "Heart_disease_UCI_imputed_FINAL.csv"), index=False)
    for strategy, vdf in variants.items():
        vdf.to_csv(os.path.join(PROCESSED_DIR, f"Heart_disease_UCI_imputed_{strategy}.csv"), index=False)

    print("\nSTEP 5: Descriptive statistics AFTER imputation (final/mode dataset)")
    summary_after = full_summary(df_final)
    summary_after.to_csv(os.path.join(REPORT_DIR, "summary_stats_AFTER_imputation.csv"))
    print(summary_after.round(3))

    print("\nSTEP 6: Before vs After comparison (mean/median/mode/std only, affected columns)")
    keys = ["mean", "median", "mode", "std"]
    before_after = pd.concat(
        {"BEFORE": summary_before.loc[cols_with_na, keys],
         "AFTER": summary_after.loc[cols_with_na, keys]},
        axis=1,
    )
    before_after.to_csv(os.path.join(REPORT_DIR, "before_after_comparison.csv"))
    print(before_after)

    print("\nSTEP 7: Generating visualizations for every column")
    for col in df_final.columns:
        if col == TARGET_COL:
            continue
        plot_distribution(df_final, col, os.path.join(FIG_DIR, f"{col}_distribution.png"))
        if col in CONTINUOUS_COLS:
            plot_boxplot(df_final, col, os.path.join(FIG_DIR, f"{col}_boxplot.png"))
        plot_target_breakdown(df_final, col, os.path.join(FIG_DIR, f"{col}_vs_target.png"))

    for col in cols_with_na:
        plot_imputation_comparison(df_raw, variants, col, os.path.join(FIG_DIR, f"{col}_imputation_comparison.png"))

    plot_correlation_heatmap(df_final, os.path.join(FIG_DIR, "correlation_heatmap.png"))

    print(f"\nAll reports saved to: {REPORT_DIR}")
    print(f"All figures saved to: {FIG_DIR}")
    print(f"Final imputed dataset saved to: {PROCESSED_DIR}")
    print("=" * 70)
    print("DONE.")


if __name__ == "__main__":
    main()
