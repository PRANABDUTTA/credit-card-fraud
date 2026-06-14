"""
Streamlit app: Credit card fraud detection.
Loads scaler + RF + SMOTE classifier from ./artifacts (Colab export or train_export.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

from inference_utils import FEATURE_COLS, dataframe_to_model_X

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"


@st.cache_resource
def load_bundle():
    model = joblib.load(ART / "fraud_model.pkl")
    scaler = joblib.load(ART / "scaler.pkl")
    with open(ART / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    defaults_path = ART / "form_defaults.joblib"
    if defaults_path.is_file():
        defaults = joblib.load(defaults_path)
    else:
        defaults = {col: 0.0 for col in FEATURE_COLS}
        defaults["Amount"] = 100.0
    return model, scaler, meta, defaults


def predict_batch(model, scaler, X: pd.DataFrame):
    Xv = scaler.transform(X)
    proba = model.predict_proba(Xv)[:, 1]
    pred = model.predict(Xv)
    return pred, proba


st.title("Credit card fraud detection")
st.markdown(
    "Score transactions using the **RF + SMOTE** model from the capstone notebook. "
    "Inputs: **Time**, **V1–V28** (PCA features), and **Amount**."
)

try:
    model, scaler, metadata, form_defaults = load_bundle()
except Exception as e:
    st.error("Could not load model files from `artifacts/`.")
    with st.expander("Technical details (for debugging)", expanded=True):
        st.code(str(e), language="text")
        st.markdown(
            "Expected files next to `app.py`:\n"
            "- `artifacts/fraud_model.pkl`\n"
            "- `artifacts/scaler.pkl`\n"
            "- `artifacts/metadata.json`\n"
            "- `artifacts/form_defaults.joblib` (optional; from `train_export.py`)\n\n"
            "Generate locally: `python train_export.py --csv ../creditcard.csv`\n\n"
            "Or copy from Colab after running the **Export Best Model** cell."
        )
    st.stop()

model_name = metadata.get("model_name", "RF + SMOTE")
metrics = metadata.get("metrics", {})
class_names = metadata.get("class_names", ["Non-Fraud", "Fraud"])

st.caption(f"Deployed model: **{model_name}**")

with st.expander("Model performance (test set)", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{metrics.get('test_accuracy', 0):.4f}")
    c2.metric("Fraud F1", f"{metrics.get('fraud_f1', 0):.4f}")
    c3.metric("Fraud precision", f"{metrics.get('fraud_precision', 0):.4f}")
    c4.metric("Fraud recall", f"{metrics.get('fraud_recall', 0):.4f}")

tab_csv, tab_form = st.tabs(["Upload CSV", "Single transaction (form)"])

with tab_csv:
    st.markdown(
        "Upload a CSV with columns **Time**, **V1–V28**, **Amount**. "
        "Column **Class** is optional (for comparison only)."
    )
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        raw = pd.read_csv(up)
        try:
            X = dataframe_to_model_X(raw)
        except Exception as ex:
            st.error(f"Could not build feature table: {ex}")
            st.stop()
        pred, proba = predict_batch(model, scaler, X)
        out = raw.copy()
        out["fraud_probability"] = proba
        out["predicted_class"] = [
            class_names[int(p)] if int(p) < len(class_names) else str(int(p))
            for p in pred
        ]
        st.dataframe(out)
        st.download_button(
            "Download predictions CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )

with tab_form:
    st.markdown("Enter one transaction (defaults = training-set medians).")

    row = {}
    row["Time"] = st.number_input(
        "Time (seconds since first transaction)",
        value=float(form_defaults.get("Time", 0.0)),
        step=1.0,
        key="f_Time",
    )
    row["Amount"] = st.number_input(
        "Amount ($)",
        min_value=0.0,
        value=float(form_defaults.get("Amount", 0.0)),
        step=0.01,
        key="f_Amount",
    )

    with st.expander("PCA features V1 – V28", expanded=False):
        v_cols = st.columns(4)
        for i, v in enumerate([f"V{j}" for j in range(1, 29)]):
            with v_cols[(i - 1) % 4]:
                row[v] = st.number_input(
                    v,
                    value=float(form_defaults.get(v, 0.0)),
                    format="%.6f",
                    key=f"f_{v}",
                )

    if st.button("Predict fraud", type="primary"):
        one = pd.DataFrame([row])
        X1 = dataframe_to_model_X(one)
        pred, proba = predict_batch(model, scaler, X1)
        is_fraud = int(pred[0]) == 1
        label = class_names[1] if is_fraud else class_names[0]
        if is_fraud:
            st.error(f"**Fraud probability:** {proba[0]:.3f}  →  **Prediction:** {label}")
        else:
            st.success(f"**Fraud probability:** {proba[0]:.3f}  →  **Prediction:** {label}")
