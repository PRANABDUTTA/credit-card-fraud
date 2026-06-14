"""Feature table for model input — matches credit_card_fraud_detection.ipynb."""

from __future__ import annotations

import pandas as pd

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def dataframe_to_model_X(df: pd.DataFrame) -> pd.DataFrame:
    """One or more rows with Time, V1–V28, Amount (Class optional)."""
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = df[FEATURE_COLS].copy()
    for col in FEATURE_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if X[FEATURE_COLS].isna().any().any():
        bad = X[FEATURE_COLS].columns[X[FEATURE_COLS].isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing values in: {bad}")
    return X.reset_index(drop=True)


def form_defaults_from_X(X: pd.DataFrame) -> dict:
    """Median per feature — for Streamlit form defaults."""
    defaults: dict = {}
    for col in FEATURE_COLS:
        defaults[col] = float(X[col].median())
    return defaults
