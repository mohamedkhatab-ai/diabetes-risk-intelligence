# DiabetesIQ — Diabetes Risk Prediction Dashboard

A dark-mode, professional Streamlit dashboard for the diabetes risk dataset,
backed by a trained **Neural Network (Keras)** and **XGBoost** classifier.

## Files
- `Diabetes Prediction.py` — original notebook script (unchanged, for reference)
- `train_model.py` — cleaned training pipeline; trains both models and saves everything the app needs to `artifacts/`
- `app.py` — the Streamlit app
- `artifacts/` — pre-trained models + preprocessor + schema (already generated for you)
- `diabetes_risk_prediction_dataset.csv` — training data

## Setup

```bash
pip install -r requirements.txt
```

## Run

Artifacts are already trained and included in `artifacts/`, so you can launch the app directly:

```bash
streamlit run app.py
```

If you ever change the dataset or want to retrain, just run:

```bash
python train_model.py
```

This regenerates `artifacts/preprocessor.pkl`, `artifacts/xgb_model.pkl`,
`artifacts/nn_model.keras`, `artifacts/feature_schema.json`, and `artifacts/metrics.json`.

## What the app does
- Tabbed input form (Demographics, Clinical Vitals, Lipid Profile, Lifestyle, Medical History)
- Choice of prediction engine: Neural Network, XGBoost, or an averaged Ensemble
- Live sidebar model metrics (accuracy, F1)
- Risk verdict badge + confidence gauge
- Side-by-side probability comparison chart between both models
- Tailored recommendations based on the predicted risk tier
- Quick-fill preset profiles (Healthy / At-Risk) for fast demoing

## Current model performance (on held-out test set)
- Neural Network: ~89.5% accuracy
- XGBoost: ~85.3% accuracy

*(Exact numbers are also shown live in the app sidebar, and in `artifacts/metrics.json`.)*
