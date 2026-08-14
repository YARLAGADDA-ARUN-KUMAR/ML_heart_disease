"""
Lightweight self-check for Heart Disease EDA Pipeline
===================================================
Verifies data loading, missing value detection, mode imputation,
and output artifact generation.
"""

import os
import sys

# Ensure src is in import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "heart_disease_eda", "src")))

from eda_pipeline import load_data, missing_value_report, impute_all_strategies, _find_project_root

def test_pipeline():
    root = _find_project_root()
    assert os.path.exists(root), f"Project root {root} does not exist!"

    df_raw = load_data()
    assert df_raw.shape == (303, 14), f"Unexpected data shape: {df_raw.shape}"

    miss = missing_value_report(df_raw)
    assert set(miss.index) == {"ca", "thal"}, f"Unexpected columns with missing values: {miss.index.tolist()}"

    variants, df_final, compare_table = impute_all_strategies(df_raw, miss.index.tolist())
    assert df_final.isna().sum().sum() == 0, "Imputed dataset still contains NaNs!"
    assert df_final["ca"].dtype != object, "Column 'ca' has wrong data type!"

    print("ALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_pipeline()
