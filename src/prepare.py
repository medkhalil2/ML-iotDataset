# MY NOTES - prepare.py
# Steps 1-2: EDA and preprocessing. This is where I found the main problems of the dataset:
#   - heavy class imbalance (attacks ~97% of flows),
#   - many exact duplicates and train/test overlap (leakage),
#   - constant and highly correlated features.
#  I spent time here because good preprocessing matters more than the choice of model.
"""Steps 1-2 - exploratory analysis and preprocessing. Run with no arguments for both, or name a step (explore, preprocess_data)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import average_precision_score, f1_score, recall_score

from src import data as P
from src.data import LABEL_COL, PROC, RESULTS, SEED, SPLITS, load_split


def explore():
    out = RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# EDA summary (CICIoT2023)\n"]
    counts = {}
    train = None

    for name in SPLITS:
        df = load_split(name)
        feats = [c for c in df.columns if c != LABEL_COL]
        X = df[feats]
        n_nan = int(X.isna().sum().sum())
        n_inf = int(np.isinf(X.to_numpy()).sum())
        const = [c for c in feats if X[c].nunique(dropna=False) <= 1]
        dups = int(df.duplicated().sum())
        counts[name] = df[LABEL_COL].value_counts()
        lines += [
            f"## {name}",
            f"- rows: {len(df):,}; features: {len(feats)}; classes: {df[LABEL_COL].nunique()}",
            f"- NaN cells: {n_nan:,}; inf cells: {n_inf:,}; exact duplicate rows: {dups:,} ({dups/len(df):.1%})",
            f"- constant columns: {const}",
            f"- memory: {df.memory_usage(deep=True).sum()/1e6:.0f} MB",
            "",
        ]
        if name == "train":
            train = df
            desc = X.describe().T[["min", "mean", "max"]]
            desc.to_csv(out / "train_feature_stats.csv")
            skew = X.sample(500_000, random_state=42).skew().sort_values(ascending=False)
            lines += ["Most skewed features (train sample): " + ", ".join(f"{k} ({v:.0f})" for k, v in skew.head(8).items()), ""]
        else:
            del df

    dist = pd.DataFrame(counts).fillna(0).astype(int)
    dist["train_share_%"] = (dist["train"] / dist["train"].sum() * 100).round(3)
    dist.sort_values("train", ascending=False).to_csv(out / "class_distribution.csv")
    benign = dist.loc[[i for i in dist.index if "benign" in i.lower()], "train"].sum()
    lines += [
        "## Class distribution (train)",
        f"- benign rows: {benign:,} ({benign/dist['train'].sum():.2%}); attack rows: {dist['train'].sum()-benign:,}",
        f"- largest class: {dist['train'].idxmax()} ({dist['train'].max():,}); smallest: {dist['train'].idxmin()} ({dist['train'].min():,})",
        f"- imbalance ratio (max/min): {dist['train'].max()/dist['train'].min():.0f}",
        "",
        dist.sort_values("train", ascending=False).to_markdown(),
    ]
    (RESULTS / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # plots
    fig, ax = plt.subplots(figsize=(9, 9))
    d = dist["train"].sort_values()
    ax.barh(d.index, d.values)
    ax.set_xscale("log")
    ax.set_title("Train class distribution (log scale)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=130)
    plt.close(fig)

    samp = train.sample(200_000, random_state=42)
    feats = [c for c in samp.columns if c != LABEL_COL]
    corr = samp[feats].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6})
    ax.tick_params(labelsize=6)
    ax.set_title("Feature correlation (200k train sample)")
    fig.tight_layout()
    fig.savefig(out / "correlation.png", dpi=130)
    plt.close(fig)
    print((RESULTS / "eda_summary.md").read_text(encoding="utf-8")[:3500])


def preprocess_data():
    """Step 2 - preprocessing: cleaning, duplicates, labels, feature selection, scaling, tuning subsample."""
    PROC.mkdir(parents=True, exist_ok=True)
    rep = ["# Preprocessing report\n"]

    # Order matters: clean -> dedup/leakage removal -> labels -> feature selection -> scaler -> subsample. Each fitted on train only.
    # load, drop NaN/inf rows
    raw = {n: load_split(n) for n in ("train", "validation", "test")}
    raw = {n: P.clean_values(d) for n, d in raw.items()}
    rep.append("## 1. Value cleaning\n- rows containing NaN/inf removed (EDA found 0): "
               + ", ".join(f"{n}={len(d):,}" for n, d in raw.items()))

    # duplicates: inside each split, then val/test rows that also exist in train
    train, val, test, st = P.dedup_splits(raw["train"], raw["validation"], raw["test"])
    del raw
    rep += ["\n## 2. Deduplication (exact duplicates, then train/val/test leakage)",
            "| split | raw | after in-split dedup | removed as seen in train | final |", "|---|---|---|---|---|"]
    for n in ("train", "validation", "test"):
        rep.append(f"| {n} | {st['raw'][n]:,} | {st['after_in_split_dedup'][n]:,} | "
                   f"{st['cross_split_removed'].get(n, '-')} | {st['final'][n]:,} |")
    tr_h = P.row_hash(train)
    assert not np.isin(P.row_hash(val), tr_h).any() and not np.isin(P.row_hash(test), tr_h).any()
    rep.append("- leakage check passed: no val/test feature vector occurs in train")

    # Create both targets once: "family" (8 classes) and "y_bin" (attack = 1).
    # fine labels -> 8 families and a binary target
    feat_cols = [c for c in train.columns if c != LABEL_COL]
    for d in (train, val, test):
        d["family"] = P.to_family(d[LABEL_COL])
        d["y_bin"] = P.to_binary(d[LABEL_COL])
    fam = pd.DataFrame({n: d["family"].value_counts() for n, d in (("train", train), ("validation", val), ("test", test))}).reindex(P.FAMILIES)
    rep += ["\n## 3. Label mapping (34 fine labels -> 8 families; binary attack=1)", fam.to_markdown()]
    for n, d in (("train", train), ("validation", val), ("test", test)):
        rep.append(f"- {n} attack share: {d['y_bin'].mean():.2%}")

    # drop constant and highly correlated columns, fit the scaler (train only)
    plan = P.fit_feature_plan(train[feat_cols + [LABEL_COL]])
    rep += ["\n## 4. Feature selection (fitted on train)",
            f"- constant columns dropped: {plan.dropped_constant}",
            f"- highly correlated (|r|>0.95) dropped -> kept partner: {plan.dropped_correlated}",
            f"- features kept: {len(plan.kept)}",
            f"- log1p applied for the linear model on skewed non-negative columns: {plan.log_cols}"]
    scaler = P.fit_scaler(train[feat_cols], plan)
    rep.append("- StandardScaler fitted on train only (applied for logistic regression only; trees need no scaling)")
    joblib.dump({"plan": plan, "scaler": scaler}, PROC / "prep.joblib")
    (PROC / "features.json").write_text(json.dumps(plan.__dict__, indent=1))

    cols = plan.kept + [LABEL_COL, "family", "y_bin"]
    train, val, test = train[cols], val[cols], test[cols]
    sub = P.stratified_subsample(train)
    rep += ["\n## 5. Tuning subsample (stratified by fine label, min 500/class)",
            f"- {len(sub):,} rows; attack share {sub['y_bin'].mean():.2%}"]

    # I compared 4 ways to handle imbalance (nothing, class weights, undersampling, SMOTE) on validation before choosing.
    # I didn't assume SMOTE is best - I tested it. The results are in imbalance_comparison.csv".
    # compare ways of handling imbalance on the subsample, scored on validation (binary, LightGBM)
    Xs, ys = sub[plan.kept], sub["y_bin"]
    Xv, yv = val[plan.kept], val["y_bin"]
    rows = []


    def run(name, X, y, **kw):
        m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.1, random_state=SEED, n_jobs=-1, verbose=-1, **kw).fit(X, y)
        p = m.predict_proba(Xv)[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append({"strategy": name, "train_rows": len(X),
                     "PR-AUC(attack)": average_precision_score(yv, p),
                     "PR-AUC(benign)": average_precision_score(1 - yv, 1 - p),
                     "macro-F1": f1_score(yv, pred, average="macro"),
                     "benign recall": recall_score(1 - yv, 1 - pred),
                     "attack recall": recall_score(yv, pred)})


    run("none", Xs, ys)
    run("class_weight=balanced", Xs, ys, class_weight="balanced")
    Xu, yu = RandomUnderSampler(sampling_strategy=0.5, random_state=SEED).fit_resample(Xs, ys)
    run("random undersampling (attack:benign=0.5 ratio)", Xu, yu)
    Xo, yo = SMOTE(sampling_strategy=0.3, random_state=SEED).fit_resample(Xs, ys)
    run("SMOTE (benign to 30% of attacks)", Xo, yo)
    cmp = pd.DataFrame(rows).round(4)
    cmp.to_csv(RESULTS / "imbalance_comparison.csv", index=False)
    rep += ["\n## 6. Imbalance strategies (binary, validation set; resampling fitted on the subsample only)", cmp.to_markdown(index=False)]

    # save
    train.to_parquet(PROC / "train.parquet")
    val.to_parquet(PROC / "validation.parquet")
    test.to_parquet(PROC / "test.parquet")
    sub.to_parquet(PROC / "train_subsample.parquet")
    (RESULTS / "preprocessing_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


STEPS = {"explore": explore, "preprocess_data": preprocess_data}


if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        print("==", step, flush=True)
        STEPS[step]()
