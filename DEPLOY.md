# Deploy fraud detection app (GitHub + Streamlit Community Cloud)

## 1. Create artifacts

**Option A — local (recommended first time):**

```bash
cd fraud-detection-streamlit
pip install -r requirements.txt
python train_export.py --csv ../creditcard.csv
```

**Option B — from Colab:** run the notebook **Export Best Model** cell, then download:

- `fraud_model.pkl`
- `scaler.pkl`
- `metadata.json`

Place them in `artifacts/`. Optionally run `train_export.py` locally to also create `form_defaults.joblib`.

## 2. Push to GitHub

```bash
git init
git add .
git commit -m "Add credit card fraud detection Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR_USER>/<YOUR_REPO>.git
git push -u origin main
```

Commit `artifacts/*.pkl` and `metadata.json` so Cloud can load the model without retraining.

## 3. Streamlit Community Cloud

1. [https://share.streamlit.io](https://share.streamlit.io) → **New app**
2. **Main file path:** `app.py`
3. **Advanced settings → Python 3.12** (not 3.14)
4. Deploy

## 4. After model changes

Re-export from Colab or `python train_export.py`, commit updated `artifacts/`, push.

## Troubleshooting

- **Missing artifacts:** ensure `fraud_model.pkl`, `scaler.pkl`, `metadata.json` are in `artifacts/` and committed.
- **sklearn load errors:** use `scikit-learn>=1.5.0,<1.7.0` in `requirements.txt` to match Colab pickles.
