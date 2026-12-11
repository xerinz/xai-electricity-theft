import sys
from pathlib import Path

import joblib
import numpy as np
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import make_features_sf  # noqa: E402

# ---- Model + thresholds (trained in ml/train_model.ipynb) ----
model = XGBClassifier()
model.load_model(str(HERE / "bill_model.json"))
feat_names = joblib.load(HERE / "feat_names.joblib")
_thr = joblib.load(HERE / "thresholds.joblib")
MED_T, HIGH_T = _thr["medium"], _thr["high"]
explainer = shap.TreeExplainer(model)

# ---- Rule layer: tunable thresholds ----
DROP_MED, DROP_HIGH = 0.40, 0.60   # last 3 months lower than previous 9 by this fraction
ZERO_MED, ZERO_HIGH = 2, 4         # months below 10% of the yearly average
SPIKE_FACTOR = 2.5                 # a month above 2.5x the median is a spike
SPIKE_MED = 3                      # spikes needed for Medium (spikes never force High)

ORDER = {"Low": 0, "Medium": 1, "High": 2}
NAMES = ["Low", "Medium", "High"]

SAMPLES = {
    "big_drop": [210, 198, 205, 190, 220, 230, 215, 200, 90, 80, 75, 70],
    "normal":   [200, 205, 198, 210, 202, 199, 207, 204, 201, 206, 203, 200],
    "spiky":    [100, 110, 300, 95, 105, 280, 100, 98, 310, 102, 99, 290],
    "zeros":    [200, 210, 0, 0, 0, 205, 198, 0, 0, 202, 200, 0],
}


def reason_text(name, x):
    if name == "mom_min":          return f"Largest single-month change: {x*100:.0f}%"
    if name == "mom_abs_max":      return f"Biggest month-to-month swing: {x*100:.0f}%"
    if name == "mom_mean":         return f"Average month-to-month change is {x*100:.0f}%"
    if name == "last3_vs_prev9":   return f"Last 3 months are {abs(1-x)*100:.0f}% {'lower' if x<1 else 'higher'} than the 9 before"
    if name == "near_zero_months": return f"{int(x)} month(s) with near-zero usage"
    if name == "cv":               return f"Usage is very uneven (variation {x:.2f})"
    if name == "trend_rel":        return f"Usage is trending {'down' if x<0 else 'up'} over the year"
    if name == "last_vs_mean":     return f"Latest month is {abs(1-x)*100:.0f}% {'below' if x<1 else 'above'} your yearly average"
    if name == "min_ratio":        return f"Lowest month is only {x*100:.0f}% of your average"
    if name == "median_ratio":     return f"Your typical month is only {x*100:.0f}% of your average, so a few months are pulling it up"
    if name == "max_ratio":        return f"Highest month is {x:.1f}x your average"
    return f"Unusual {name.replace('_', ' ')}"


def rule_check(w):
    """Returns (band, reasons, flagged_month_indices)."""
    eps = 1e-6
    band = 0
    reasons, flagged = [], set()
    mean = w.mean()

    prev9 = w[:-3].mean()
    if prev9 > eps:
        drop = 1 - w[-3:].mean() / prev9
        if drop >= DROP_MED:
            band = max(band, 2 if drop >= DROP_HIGH else 1)
            reasons.append(f"Your last 3 months dropped {drop*100:.0f}% compared with the 9 before")
            flagged.update([9, 10, 11])

    if mean > eps:
        zero_idx = [i for i in range(12) if w[i] < 0.1 * mean]
        if len(zero_idx) >= ZERO_MED:
            band = max(band, 2 if len(zero_idx) >= ZERO_HIGH else 1)
            reasons.append(f"{len(zero_idx)} month(s) show near-zero usage")
            flagged.update(zero_idx)

    med = float(np.median(w))
    if med > eps:
        spike_idx = [i for i in range(12) if w[i] > SPIKE_FACTOR * med]
        if len(spike_idx) >= SPIKE_MED:
            band = max(band, 1)
            reasons.append(f"{len(spike_idx)} month(s) are more than {SPIKE_FACTOR}x your typical usage")
            flagged.update(spike_idx)

    return NAMES[band], reasons, sorted(flagged)


def analyze_months(months):
    w = np.array(months, dtype=float)
    x = np.array([make_features_sf(w)])

    # NOTE: model score is not a real probability (scale_pos_weight), so it is never returned.
    score = float(model.predict_proba(x)[0, 1])
    model_band = "High" if score >= HIGH_T else "Medium" if score >= MED_T else "Low"
    rule_band, rule_reasons, flagged = rule_check(w)
    band = NAMES[max(ORDER[model_band], ORDER[rule_band])]

    reasons = []
    if band != "Low":
        sv = explainer.shap_values(x)[0]
        top = [i for i in np.argsort(sv)[::-1] if sv[i] > 0][:3]
        reasons = [{"text": t, "source": "rule"} for t in rule_reasons]
        reasons += [{"text": reason_text(feat_names[i], x[0][i]), "source": "model"} for i in top]
        reasons = reasons[:5]

    summary = {
        "Low": "No unusual pattern found in your last 12 months.",
        "Medium": "Some unusual changes in your usage. Worth a closer look.",
        "High": "Strong unusual pattern in your usage. Check your meter and bills.",
    }[band]

    return {
        "risk_band": band,
        "summary": summary,
        "reasons": reasons,
        "chart": {
            "labels": [f"M{i+1}" for i in range(12)],
            "values": [round(float(v), 1) for v in w],
            "average": round(float(w.mean()), 1),
            "flagged": flagged,
        },
    }


# ---- API ----
app = FastAPI(title="Bill Anomaly Check")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    months: list[float]  # 12 monthly kWh values, oldest first, newest last

    @field_validator("months")
    @classmethod
    def check_months(cls, v):
        if len(v) != 12:
            raise ValueError("Provide exactly 12 monthly kWh values (oldest to newest).")
        if any((not np.isfinite(m)) or m < 0 for m in v):
            raise ValueError("Values must be non-negative numbers.")
        return v


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    return analyze_months(req.months)


@app.get("/api/sample")
def sample():
    return {"samples": SAMPLES}


@app.get("/api/health")
def health():
    return {"status": "ok"}
