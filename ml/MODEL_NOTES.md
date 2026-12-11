# Model Notes: Bill Anomaly Check

Consumer-side prototype that flags unusual patterns in 12 months of electricity usage.
It is a screening aid, not proof of theft or a billing error.

## Data (not included in this repo)
- SGCC electricity theft dataset (State Grid Corporation of China), downloaded from Kaggle.
- Expected file: `data set.csv` (not committed: large, and Kaggle terms apply).
- To reproduce: download it from Kaggle yourself, place it at `/content/data set.csv` (Colab)
  or update the path in `ml/train_model.ipynb`.
- 42,372 consumers, about 8.5% labelled as theft.

## Preprocessing
- Daily readings aggregated into 34 monthly totals per consumer (30-day blocks).
- 12-month sliding windows, stride 6.
- Train/test split by consumer (80/20, stratified) so windows from one consumer never appear in both sets.

## Model
- XGBoost on 11 scale-free features (no absolute kWh levels): cv, min/max/median ratio,
  month-to-month change (min, mean, abs max), last3 vs prev9, near-zero months,
  relative trend, last vs mean.
- Consumer-level AUC 0.715 (window-level 0.652).
- A 0.761 AUC model that used absolute kWh levels was rejected because it would not
  generalise to households with different consumption levels.
- `risk_score` is NOT a probability (class weighting via scale_pos_weight). The API returns only the band.

## Risk bands
- Model band from score thresholds: top 5% = High, next 15% = Medium, rest Low
  (`backend/thresholds.joblib`).
- Rule layer in `backend/main.py` (thresholds are tunable constants at the top of the file):
  big last-3-month drop, near-zero months, spike months.
- Final band = the higher of the model band and the rule band.
- Rule thresholds were set by hand for the prototype, not tuned on the dataset.

## Explanations
- SHAP TreeExplainer: top positive features converted to plain-language reasons.

## API
- `POST /api/analyze`: body `{"months": [12 monthly kWh values, oldest first]}`.
  Returns `risk_band`, `summary`, `reasons`, `chart`.
- `GET /api/sample`: example inputs. `GET /api/health`: health check.
- Run: `cd backend && pip install -r requirements.txt && uvicorn main:app --reload`

## Limitations
- AUC 0.715 is modest; expect false positives and misses.
- Trained on Chinese grid data, so it may not match local usage patterns.
- Needs exactly 12 months of data.
