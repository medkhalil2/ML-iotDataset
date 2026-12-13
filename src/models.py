# MY NOTES - models.py
# One place that defines my 3 tree models (Random Forest, LightGBM, XGBoost) and what I search for each.
# SAY: "I compared three families of tree ensembles against a logistic-regression baseline".
"""Model builders, search spaces and fit/score helpers for random forest, LightGBM and XGBoost,
plus the latency and size helpers used in the deployment benchmark.

task is "binary" (1 = attack) or "family" (integer index into data.FAMILIES).
Class weighting is a searched parameter `cw` ("none" or "balanced"), applied as sample weights.
"""
import time

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.data import SEED

# cw = class weighting. I treat it as a hyper-parameter: let validation decide if "balanced" helps.
CW = ["none", "balanced"]
SPACES = {
    "rf": {"n_estimators": [100, 150], "max_depth": [None, 20, 30], "min_samples_leaf": [1, 2, 5],
           "max_features": ["sqrt", 0.5], "cw": CW},
    "lgbm": {"n_estimators": [200, 400, 600], "learning_rate": [0.05, 0.1, 0.2], "num_leaves": [31, 63, 127, 255],
             "min_child_samples": [10, 20, 50], "subsample": [0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [0.0, 1.0, 5.0], "cw": CW},
    "xgb": {"n_estimators": [200, 400, 600], "max_depth": [6, 8, 10, 12], "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5], "cw": CW},
}
# Number of random-search trials per model (kept small because each trial is slow on 500k rows).
N_ITER = {"rf": 6, "lgbm": 10, "xgb": 8}
NAMES = ("rf", "lgbm", "xgb")


def build(name: str, params: dict, device: str = "cpu"):
    """Return an unfitted sklearn-API estimator (the `cw` key is ignored here)."""
    p = {k: v for k, v in params.items() if k != "cw"}
    if name == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **p)
    if name == "lgbm":
        return lgb.LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1,
                                  subsample_freq=1 if p.get("subsample", 1.0) < 1.0 else 0, **p)
    if name == "xgb":
        return xgb.XGBClassifier(random_state=SEED, tree_method="hist", device=device, n_jobs=-1, **p)
    raise ValueError(name)


def fit(name: str, params: dict, X, y, device: str = "cpu"):
    est = build(name, params, device)
    w = compute_sample_weight("balanced", y) if params.get("cw") == "balanced" else None
    return est.fit(X, y, sample_weight=w)


def score(est, X, task: str) -> np.ndarray:
    """Binary: P(attack) vector. Family: (n, 8) probability matrix."""
    p = est.predict_proba(X)
    return p[:, 1] if task == "binary" else p


# Why PR-AUC on the BENIGN class? Attacks are ~97% of flows, so PR-AUC on attacks is almost always near 1 and tells nothing.
# The benign class is the rare, informative one. For the 8-class task I use macro-F1 so small families count as much as big ones.
def selection_score(task: str, y_true, s) -> float:
    """Validation criterion: binary -> PR-AUC of the benign (minority) class; family -> macro-F1."""
    y_true = np.asarray(y_true)
    if task == "binary":
        return float(average_precision_score(1 - y_true, 1 - s))
    return float(f1_score(y_true, s.argmax(1), average="macro"))


# Deployment benchmark helpers: can this run on a small IoT gateway? I measure speed (batch and per flow) and file size.
# ---- latency and size (deployment benchmark)
def latency_ms_per_1k(predict, X, repeats: int = 5) -> float:
    """Median wall-clock ms to score 1000 flows in one batch (CPU)."""
    X = X.iloc[:1000] if hasattr(X, "iloc") else X[:1000]
    predict(X)  # warm-up
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        predict(X)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def single_flow_ms(predict, X, n: int = 200) -> float:
    """Median ms to score one flow (batch size 1), as in a per-flow gateway."""
    times = []
    for i in range(n):
        row = X.iloc[i:i + 1] if hasattr(X, "iloc") else X[i:i + 1]
        t = time.perf_counter()
        predict(row)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def size_mb(obj, path) -> float:
    """Serialized size in MB (compress=0 so sizes are comparable across models)."""
    joblib.dump(obj, path, compress=0)
    return path.stat().st_size / 1e6
