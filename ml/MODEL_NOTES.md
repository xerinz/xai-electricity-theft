# Model notes: Bill Anomaly Check

**Input:** exactly 12 monthly kWh values.
**Output:** risk_band (Low/Medium/High), up to 3 reasons (SHAP), notes (informational), chart (values + peer line).
There is no probability output (scale_pos_weight makes scores uncalibrated).

## How it works
- XGBoost on 16 features: 11 scale-free own-pattern features + 5 peer features (home vs similar-usage homes).
- Peer groups = 11 usage-level bands from SGCC (NOT real neighbourhoods). Reference profiles in peer_ref.joblib.
- Band from model score only: top 5% of scores = High, next 15% = Medium.
- Rule checks (3-month drop, near-zero months, spike months) are notes only. Tested on SGCC: no lift over base rate (precision 0.04-0.10 vs 8.5% base), so they never change the band.

## Results (SGCC, 80/20 split by consumer, no leakage)
- Consumer-level AUC 0.748, window-level AUC 0.685
- High band: precision 0.30 (about 3.5x the 8.5% base rate), recall 0.18
- Without peer features: consumer AUC 0.715, High precision 0.23, recall 0.13
- Peer gain held when peer profiles were time-shifted or collapsed to one reference per group.

## Limits
- Trained on SGCC (China, 2014-2016), not validated on Bangladeshi bills; peer bands need re-cutting on local data.
- Screening aid, not proof of theft. Misses most theft; will not catch fake-data injection.
- Imputation and outlier capping were done before the split (see paper), so results may be slightly optimistic.
- Do not use the old 13-feature or no-peer model files.

## Files
main.py, features.py (shared feature code, keep in sync), bill_model.json, feat_names.joblib, thresholds.joblib, peer_ref.joblib, requirements.txt.
Run: pip install -r requirements.txt; uvicorn main:app --reload (from backend/).
Data: SGCC dataset from Kaggle, not committed.
