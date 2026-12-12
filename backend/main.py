import numpy as np, joblib, shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from xgboost import XGBClassifier

from features import make_all_features, group_of

app = FastAPI(title="Bill Anomaly Check")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model = XGBClassifier()
model.load_model("bill_model.json")
feat_names = joblib.load("feat_names.joblib")
th = joblib.load("thresholds.joblib")
peer = joblib.load("peer_ref.joblib")
EDGES, PEER_REF = peer["edges"], peer["peer_ref"]
explainer = shap.TreeExplainer(model)


def reason_text(name, x):
    t = {
        "mom_min": f"Largest single-month change: {x*100:.0f}%",
        "mom_abs_max": f"Biggest month-to-month swing: {x*100:.0f}%",
        "mom_mean": f"Average month-to-month change is {x*100:.0f}%",
        "last3_vs_prev9": f"Last 3 months are {abs(1-x)*100:.0f}% {'lower' if x < 1 else 'higher'} than the 9 before",
        "near_zero_months": f"{int(x)} month(s) with near-zero usage",
        "cv": f"Usage is very uneven (variation {x:.2f})",
        "trend_rel": f"Usage is trending {'down' if x < 0 else 'up'} over the year",
        "last_vs_mean": f"Latest month is {abs(1-x)*100:.0f}% {'below' if x < 1 else 'above'} your yearly average",
        "min_ratio": f"Lowest month is only {x*100:.0f}% of your average",
        "max_ratio": f"Highest month is {x:.1f}x your average",
        "median_ratio": f"Typical month is {x*100:.0f}% of your average",
        "vs_peer_level": f"Your usage is {x*100:.0f}% of similar homes' average",
        "vs_peer_last3": f"Your last 3 months are {x*100:.0f}% of similar homes' last 3",
        "drop_minus_peer_drop": "Your recent usage changed differently from similar homes",
        "peer_corr": f"Your monthly pattern differs from similar homes (match {x:.2f})",
        "peer_gap": f"Your months differ from similar homes by {x*100:.0f}% on average",
    }
    return t.get(name, f"Unusual {name.replace('_', ' ')}")


def rule_flags(w):
    """Informational notes only. They do NOT change the risk band
    (per-rule tests on SGCC showed no lift over the base rate)."""
    out, mean, med = [], w.mean(), np.median(w)
    prev9, last3 = w[:-3].mean(), w[-3:].mean()
    zeros = int((w < 0.1 * mean).sum()) if mean > 0 else len(w)
    if prev9 > 0 and last3 < 0.5 * prev9:
        out.append(f"Last 3 months are {(1 - last3 / prev9) * 100:.0f}% lower than the 9 before")
    if zeros >= 2:
        out.append(f"{zeros} months with near-zero usage (empty home, travel or meter fault?)")
    if med > 0 and zeros < 3:
        spikes = int((w > 2 * med).sum())
        if spikes >= 3:
            out.append(f"{spikes} months are more than 2x your typical month")
    return out


def analyze(months):
    w = np.array(months, dtype=float)
    x = np.array([make_all_features(w, PEER_REF, EDGES)])
    score = float(model.predict_proba(x)[0, 1])
    band = "High" if score >= th["high"] else "Medium" if score >= th["medium"] else "Low"

    sv = explainer.shap_values(x)[0]
    top = [i for i in np.argsort(sv)[::-1] if sv[i] > 0][:6]
    model_reasons = [{"text": reason_text(feat_names[i], x[0][i]), "source": "model"} for i in top]
    skip = ("Typical month", "0 month(s)")
    model_reasons = [r for r in model_reasons if not r["text"].startswith(skip)][:3]
    notes = rule_flags(w)
    model_reasons = [r for r in model_reasons if r["text"] not in notes]

    if band == "Low":
        msg = ("Model risk is low, but please check the notes below"
               if notes else "No unusual billing pattern found")
        reasons = [{"text": msg, "source": "none"}]
    else:
        reasons = model_reasons

    return {
        "risk_band": band,
        "reasons": reasons,
        "notes": notes,
        "chart": {
            "months": [f"M{i+1}" for i in range(len(w))],
            "values": w.tolist(),
            "peer": [round(float(v), 1) for v in PEER_REF[group_of(w, EDGES)]],
        },
    }


class Bills(BaseModel):
    months: list[float]


@app.post("/api/analyze")
def analyze_endpoint(b: Bills):
    if len(b.months) != 12 or any(v < 0 for v in b.months):
        raise HTTPException(422, "Enter exactly 12 non-negative monthly kWh values.")
    return analyze(b.months)


@app.get("/api/sample")
def sample():
    return {
        "normal":     [200, 205, 198, 210, 202, 199, 207, 204, 201, 206, 203, 200],
        "suspicious": [210, 198, 205, 190, 220, 230, 215, 200, 90, 80, 75, 70],
        "faulty":     [200, 210, 0, 0, 0, 205, 198, 0, 0, 202, 200, 0],
    }
