"""
Train RF + SMOTE (best ML model from the notebook) and save artifacts for Streamlit.

Run from repo root:
  python train_export.py
  python train_export.py --csv ../creditcard.csv

Or export from Colab (Part C cell) and copy fraud_model.pkl, scaler.pkl, metadata.json here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from inference_utils import FEATURE_COLS, form_defaults_from_X

SEED = 42
CLASS_NAMES = ["Non-Fraud", "Fraud"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("../creditcard.csv"),
        help="Path to creditcard.csv",
    )
    args = parser.parse_args()
    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv.resolve()}")

    df = pd.read_csv(args.csv)
    X = df[FEATURE_COLS]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=SEED)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    model.fit(X_train_smote, y_train_smote)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    test_acc = (y_pred == y_test).mean()

    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )

    out = Path("artifacts")
    out.mkdir(exist_ok=True)

    metadata = {
        "project": "credit_card_fraud_detection",
        "model_name": "RF + SMOTE",
        "model_type": "ML",
        "feature_columns": FEATURE_COLS,
        "class_names": CLASS_NAMES,
        "metrics": {
            "test_accuracy": float(test_acc),
            "fraud_precision": float(p[1]),
            "fraud_recall": float(r[1]),
            "non_fraud_precision": float(p[0]),
            "non_fraud_recall": float(r[0]),
            "fraud_f1": float(f[1]),
        },
    }

    joblib.dump(model, out / "fraud_model.pkl")
    joblib.dump(scaler, out / "scaler.pkl")
    joblib.dump(form_defaults_from_X(X_train), out / "form_defaults.joblib")
    with open(out / "metadata.json", "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    print("Saved:", out / "fraud_model.pkl")
    print("Saved:", out / "scaler.pkl")
    print("Saved:", out / "metadata.json")
    print("Saved:", out / "form_defaults.joblib")
    print(f"Test accuracy: {test_acc:.4f} | Fraud F1: {f[1]:.4f}")


if __name__ == "__main__":
    main()
