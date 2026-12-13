# MY NOTES - data.py
# Shared helpers used by every step. The most important idea of my project lives here: NO LEAKAGE.
# Anything learned from data (dropped columns, scaler) is fitted on the TRAIN split only.
# I removed duplicates and any validation/test flow that also appears in train (about 29%), otherwise my scores would be inflated.
"""Paths, raw data loading and preprocessing helpers for CICIoT2023.
Anything learned from the data (dropped columns, scaler) is fitted on train only.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Seed 42 everywhere so my results are reproducible if someone re-runs them.
# ---- paths and constants
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "ciciot"
PROC = RAW / "processed"
RESULTS = ROOT / "results"
MODELS = RESULTS / "models"
LABEL_COL = "label"
SPLITS = ("train", "validation", "test")


# ---- loading
# float32 instead of float64: the dataset is ~2.3 GB, this halves the memory so it fits on my machine.
def load_split(name: str, nrows: int | None = None) -> pd.DataFrame:
    """Read data/ciciot/<name>.csv: float32 features, string label."""
    path = RAW / f"{name}.csv"
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: "float32" for c in header if c != LABEL_COL}
    return pd.read_csv(path, nrows=nrows, dtype=dtypes, engine="c")


# ---- preprocessing
BENIGN = "BenignTraffic"

# The dataset has 34 fine attack labels. I grouped them into 8 families (DDoS, DoS, Mirai, Recon, Spoofing, Web,
# BruteForce, Benign) because many fine labels are almost the same traffic pattern and are hard to separate.
# SAY: "two tasks: binary (benign vs attack) and 8-class family classification".
_FAMILIES = {
    "DDoS": [
        "DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood", "DDoS-ICMP_Fragmentation",
        "DDoS-PSHACK_Flood", "DDoS-RSTFINFlood", "DDoS-SYN_Flood", "DDoS-SlowLoris",
        "DDoS-SynonymousIP_Flood", "DDoS-TCP_Flood", "DDoS-UDP_Flood", "DDoS-UDP_Fragmentation",
    ],
    "DoS": ["DoS-HTTP_Flood", "DoS-SYN_Flood", "DoS-TCP_Flood", "DoS-UDP_Flood"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"],
    "Recon": ["Recon-HostDiscovery", "Recon-OSScan", "Recon-PingSweep", "Recon-PortScan", "VulnerabilityScan"],
    "Spoofing": ["MITM-ArpSpoofing", "DNS_Spoofing"],
    "Web": ["SqlInjection", "CommandInjection", "XSS", "BrowserHijacking", "Backdoor_Malware", "Uploading_Attack"],
    "BruteForce": ["DictionaryBruteForce"],
    "Benign": [BENIGN],
}
LABEL_MAP = {lab: fam for fam, labs in _FAMILIES.items() for lab in labs}
FAMILIES = list(_FAMILIES)  # fixed order -> class ids


def to_family(labels: pd.Series) -> pd.Series:
    """Map the 34 fine labels to 8 classes. Raises KeyError on an unknown label."""
    unknown = set(labels.unique()) - LABEL_MAP.keys()
    if unknown:
        raise KeyError(f"unknown labels: {sorted(unknown)}")
    return labels.map(LABEL_MAP)


# Binary target: 1 = attack, 0 = benign. Attack is the "positive" class everywhere in my code.
def to_binary(labels: pd.Series) -> pd.Series:
    """1 = attack, 0 = benign."""
    return (labels != BENIGN).astype("int8")


# Safety net: EDA found no NaN/inf, but I kept this check so the pipeline fails loudly if the data ever changes.
def clean_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +-inf by NaN, then drop rows with any NaN feature."""
    feats = [c for c in df.columns if c != LABEL_COL]
    X = df[feats].to_numpy()
    bad = ~np.isfinite(X).all(axis=1)
    return df.loc[~bad] if bad.any() else df


# I hash only the features (not the label) so that identical flows labelled differently are also caught as duplicates.
def row_hash(df: pd.DataFrame) -> np.ndarray:
    """64-bit hash of the feature vector only (label excluded)."""
    feats = [c for c in df.columns if c != LABEL_COL]
    return pd.util.hash_pandas_object(df[feats], index=False).to_numpy()


# KEY STEP for the defense: this is my leakage control. First remove duplicates inside each split,
# then remove val/test flows that exist in train. The data has no timestamps, so a time-based split was impossible.
def dedup_splits(train, val, test):
    """Drop in-split exact duplicates, then drop val/test rows whose feature vector occurs in train.

    Returns (train, val, test, stats). Rows with the same features but a different label
    count as the same flow (ambiguous), so they are removed from val/test as well.
    """
    stats = {"raw": {"train": len(train), "validation": len(val), "test": len(test)}}
    train, val, test = (d.drop_duplicates() for d in (train, val, test))
    stats["after_in_split_dedup"] = {"train": len(train), "validation": len(val), "test": len(test)}
    th = row_hash(train)
    out = []
    for name, d in (("validation", val), ("test", test)):
        keep = ~np.isin(row_hash(d), th)
        stats.setdefault("cross_split_removed", {})[name] = int((~keep).sum())
        out.append(d.loc[keep])
    val, test = out
    stats["final"] = {"train": len(train), "validation": len(val), "test": len(test)}
    return train, val, test, stats


@dataclass
class FeaturePlan:
    kept: list
    dropped_constant: list
    dropped_correlated: dict  # dropped column -> the kept column it duplicates
    log_cols: list = field(default_factory=list)  # heavy-tailed, non-negative: log1p for linear model


# Feature selection: drop constant columns, then greedily drop columns correlated above 0.95 with one I already kept.
# Also find heavy-tailed columns (skew > 5): they get log1p, but only for the linear model.
def fit_feature_plan(train: pd.DataFrame, corr_thresh: float = 0.95, skew_thresh: float = 5.0,
                     sample: int = 500_000) -> FeaturePlan:
    feats = [c for c in train.columns if c != LABEL_COL]
    const = [c for c in feats if train[c].nunique() <= 1]
    cand = [c for c in feats if c not in const]
    s = train[cand].sample(min(sample, len(train)), random_state=SEED)
    corr = s.corr().abs()
    dropped, kept = {}, []
    for c in cand:  # greedy: keep the first of every highly correlated group
        partner = next((k for k in kept if corr.loc[c, k] > corr_thresh), None)
        if partner is None:
            kept.append(c)
        else:
            dropped[c] = partner
    skew = s[kept].skew()
    log_cols = [c for c in kept if skew[c] > skew_thresh and s[c].min() >= 0]
    return FeaturePlan(kept, const, dropped, log_cols)


# Trees don't care about scale or skew, so this transform is only for logistic regression.
def linear_transform(X: pd.DataFrame, plan: FeaturePlan) -> np.ndarray:
    """log1p on heavy-tailed columns; used only for the linear model."""
    X = X[plan.kept].astype("float32").copy()
    X[plan.log_cols] = np.log1p(X[plan.log_cols])
    return X.to_numpy()


def fit_scaler(train_X: pd.DataFrame, plan: FeaturePlan) -> StandardScaler:
    return StandardScaler().fit(linear_transform(train_X, plan))


# Tuning on all of train would take hours. I take ~500k rows but guarantee at least 500 per class so rare attacks stay represented.
def stratified_subsample(df: pd.DataFrame, n_total: int = 500_000, min_per_class: int = 500) -> pd.DataFrame:
    """Proportional by fine label, but at least `min_per_class` rows (or all) per class."""
    frac = n_total / len(df)
    parts = []
    for _, g in df.groupby(LABEL_COL, sort=False):
        n = min(len(g), max(min_per_class, int(round(len(g) * frac))))
        parts.append(g.sample(n, random_state=SEED))
    return pd.concat(parts).sample(frac=1.0, random_state=SEED)
