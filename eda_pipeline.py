"""
Root entry point for Heart Disease EDA Pipeline.
Delegates directly to heart_disease_eda/src/eda_pipeline.py.
"""
import os
import sys

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "heart_disease_eda", "src"))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from eda_pipeline import main

if __name__ == "__main__":
    main()
