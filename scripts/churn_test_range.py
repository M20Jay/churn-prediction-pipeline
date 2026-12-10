"""Churn: score the sealed test set with the SAVED pipeline and put 95% ranges on the results.

Nothing is tuned here. It loads src/churn_pipeline.pkl and src/threshold.json (saved by notebook 04),
rebuilds the same split (test_size=0.2, stratified, random_state=42) and bootstraps the 1,409 test customers.
Run from the repo root:  python scripts/churn_test_range.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation import total_cost  # noqa: E402

DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL = ROOT / "src" / "churn_pipeline.pkl"
THRESHOLD = ROOT / "src" / "threshold.json"
N_BOOT = 1000
SEED = 42

for path in (DATA, MODEL, THRESHOLD):
    if not path.exists():
        sys.exit(f"STOP: missing file {path}")

# Same cleaning, features and split as notebook 04 (sections 2 and 3)
df = pd.read_csv(DATA)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 72], labels=["New", "Mid", "Loyal"]).astype(str)
df["charges_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)
df["is_high_value"] = (df["MonthlyCharges"] > 70).astype(int)

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipe = joblib.load(MODEL)
threshold = json.load(open(THRESHOLD))["threshold"]
p = pipe.predict_proba(X_test)[:, 1]
y_arr = y_test.to_numpy()
flag = (p >= threshold).astype(int)
n = len(y_arr)


def metrics(idx):
    yb, pb, fb = y_arr[idx], p[idx], flag[idx]
    cost_model = total_cost(yb, fb)
    cost_all = total_cost(yb, np.ones(len(yb), dtype=int))
    cost_none = total_cost(yb, np.zeros(len(yb), dtype=int))
    return {
        "ROC-AUC": roc_auc_score(yb, pb),
        "PR-AUC": average_precision_score(yb, pb),
        "Brier": brier_score_loss(yb, pb),
        "Cost, model": cost_model,
        "Cost, flag everyone": cost_all,
        "Cost, flag nobody": cost_none,
        "Saved vs flag everyone": cost_all - cost_model,
        "Saved vs flag nobody": cost_none - cost_model,
    }


point = metrics(np.arange(n))
rng = np.random.default_rng(SEED)
boots = [metrics(rng.integers(0, n, n)) for _ in range(N_BOOT)]

print(f"Test customers: {n}   churners: {int(y_arr.sum())} ({y_arr.mean():.1%})   threshold: {threshold:.4f}")
print(f"Flagged: {int(flag.sum())}   (bootstrap: {N_BOOT} resamples, seed {SEED})")
print()
print(f"{'Measure':<26}{'Point':>10}{'95% range':>26}")
for name, value in point.items():
    draws = np.array([b[name] for b in boots])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    if name in ("ROC-AUC", "PR-AUC", "Brier"):
        print(f"{name:<26}{value:>10.4f}{f'{lo:.4f} to {hi:.4f}':>26}")
    else:
        print(f"{name:<26}{value:>10.0f}{f'{lo:.0f} to {hi:.0f}':>26}")
print()
print("Cost rule: 1 per customer flagged (offer) + 5 per churner not flagged.")
print(f"Reproduces the notebook (ROC-AUC 0.8458, PR-AUC 0.6576, cost 946): "
      f"{round(point['ROC-AUC'], 4) == 0.8458 and round(point['PR-AUC'], 4) == 0.6576 and point['Cost, model'] == 946}")
