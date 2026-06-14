# Credit card fraud detection (Streamlit)

**Folder:** `fraud-detection-streamlit` (inside Capstone Project 2)

Streamlit UI to score credit card transactions for fraud using the **RF + SMOTE** model from the capstone notebook.

## Run locally

```bash
cd fraud-detection-streamlit
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_export.py --csv ../creditcard.csv
streamlit run app.py
```

## Artifacts

| File | Purpose |
|------|---------|
| `artifacts/fraud_model.pkl` | Trained Random Forest (SMOTE-balanced) |
| `artifacts/scaler.pkl` | StandardScaler |
| `artifacts/metadata.json` | Model name, features, test metrics |
| `artifacts/form_defaults.joblib` | Form defaults (from `train_export.py`) |

**From Colab:** copy `fraud_model.pkl`, `scaler.pkl`, and `metadata.json` from `/content/artifacts/`. Run `train_export.py` once locally to add `form_defaults.joblib`, or use the app without it (defaults to 0 / Amount=100).

## Repo contents

| Item | Purpose |
|------|--------|
| `app.py` | Streamlit UI (CSV upload + single-transaction form) |
| `inference_utils.py` | Feature column handling |
| `train_export.py` | Regenerate `artifacts/` from `creditcard.csv` |
| `../credit_card_fraud_detection.ipynb` | Full ML + DL workflow |

## Deploy

See **[DEPLOY.md](DEPLOY.md)** for GitHub + Streamlit Community Cloud.
