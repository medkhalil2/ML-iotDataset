# MY NOTES - analysis.py
# Steps 7-8: explainability (SHAP) and the deployment benchmark.
# a detector that can't be explained is hard to trust. that's why I used SHAP
#  to show which features push a 
# flow towards attack or benign, and which features each attack family is recognised by.

import copy
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score

from src import data as P, models as M
from src.data import LABEL_COL, MODELS, PROC, RESULTS, SEED
from src.metrics import rate_at_threshold, threshold_at_fpr
from src.models import latency_ms_per_1k, single_flow_ms, size_mb


def explain():
    
    # I use a sample of up to 1000 flows per label from VALIDATION (not test) so rare attacks also show up in the plots.
    out = RESULTS / "explain"
    out.mkdir(exist_ok=True)
    val = pd.read_parquet(PROC / "validation.parquet")
    feats = [c for c in val.columns if c not in (LABEL_COL, "family", "y_bin")]
    samp = val.groupby(LABEL_COL, group_keys=False)[val.columns.tolist()].apply(lambda g: g.sample(min(len(g), 1000), random_state=SEED))
    X = samp[feats]
    fam = samp["family"].to_numpy()


    def contribs(task):
        est = joblib.load(MODELS / f"xgb_{task}.joblib")
        return est, est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)


    # binary model (attack vs benign)
    est_b, cb = contribs("binary")
    sb = cb[:, :-1]
    # Beeswarm plot: which features push a flow towards ATTACK and by how much.
    shap.summary_plot(sb, X, show=False, max_display=15)
    plt.title("SHAP, XGBoost binary (positive = pushes towards ATTACK)")
    plt.tight_layout()
    plt.savefig(out / "shap_binary_beeswarm.png", dpi=130)
    plt.close()
    imp = pd.DataFrame({"mean_abs_shap": np.abs(sb).mean(0)}, index=feats)
    imp["xgb_gain"] = pd.Series(est_b.get_booster().get_score(importance_type="total_gain")).reindex(feats).fillna(0)
    imp["xgb_gain"] /= imp["xgb_gain"].sum()
    # Three independent importance measures (SHAP, XGBoost gain, RF impurity). If they agree, the conclusion is more trustworthy.
    rf = joblib.load(MODELS / "rf_binary.joblib")
    imp["rf_impurity"] = rf.feature_importances_
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(out / "feature_importance_binary.csv")
    imp[["mean_abs_shap", "xgb_gain", "rf_impurity"]].head(15)[::-1].plot.barh(figsize=(9, 7), subplots=True, layout=(1, 3), legend=False, sharey=True)
    plt.tight_layout()
    plt.savefig(out / "importance_comparison_binary.png", dpi=130)
    plt.close()

    # Per-family SHAP: what each attack type is recognised by (e.g. scans vs floods use different features).
    # 8-class model: mean |SHAP| of each class's own score, per feature
    est_f, cf = contribs("family")
    cf = cf[:, :, :-1]  # (n, 8, F)
    mat = pd.DataFrame({fm: np.abs(cf[fam == fm, i, :]).mean(0) for i, fm in enumerate(P.FAMILIES)}, index=feats)
    mat.to_csv(out / "feature_importance_family.csv")
    # IAT (inter-arrival time) dominates everything. I exclude it from this plot so the other features become visible,
    # and I test whether IAT is a shortcut in evaluate.py (iat_ablation). Likely jury question!
    top = mat.drop(index="IAT").max(axis=1).sort_values(ascending=False).head(15).index  # IAT excluded: it dominates every class (see tables)
    fig, ax = plt.subplots(figsize=(8, 7))
    norm = mat.loc[top] / mat.loc[top].max(axis=0)
    im = ax.imshow(norm.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(8), P.FAMILIES, rotation=45, ha="right")
    ax.set_yticks(range(len(top)), top)
    ax.set_title("mean |SHAP| of a family's own score on its own flows\n(column-normalised, IAT excluded)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / "shap_family_heatmap.png", dpi=130)
    plt.close(fig)

    print("sample size", len(samp), samp["family"].value_counts().to_dict())
    print(imp.head(12).round(4).to_markdown())
    for fm in P.FAMILIES:
        print(fm, mat[fm].sort_values(ascending=False).head(5).round(3).to_dict())

    # Windows quirk I ran into: Python crashed at exit with GPU models still alive, so I free them explicitly.
    # free the GPU models before exiting; without this Python crashed on shutdown here (Windows)

    del est_b, est_f, rf
    gc.collect()


# Benchmark: for a small IoT gateway, accuracy is not enough - latency and model size matter too.
# I compare the full models with compressed versions (fewer trees, fewer features).
def benchmark():
    """Step 8 - latency and size of each model, plus smaller variants for constrained gateways."""
    prep = joblib.load(PROC / "prep.joblib")
    plan, scaler = prep["plan"], prep["scaler"]
    val, test = pd.read_parquet(PROC / "validation.parquet"), pd.read_parquet(PROC / "test.parquet")
    train = pd.read_parquet(PROC / "train.parquet")
    allf = plan.kept
    yv, yt = val["y_bin"].to_numpy(), test["y_bin"].to_numpy()
    rank = pd.read_csv(RESULTS / "explain" / "feature_importance_binary.csv", index_col=0)["mean_abs_shap"].sort_values(ascending=False)
    xgb_params = json.loads((RESULTS / "tuning" / "xgb_binary.json").read_text())["best_params"]
    tmp = MODELS / "_bench.joblib"

    variants = {}  # name -> (features, predict_fn(X)->score, object-to-size, n_trees)


    def load(n, cpu=False):
        est = joblib.load(MODELS / f"{n}_binary.joblib")
        if cpu:
            est.set_params(device="cpu")
        return est


    lr = load("lr")
    variants["Logistic Regression"] = (allf, lambda X: lr.predict_proba(scaler.transform(P.linear_transform(X, plan)))[:, 1], lr, "-")
    rf = load("rf")
    variants["Random Forest (100 trees, depth 20)"] = (allf, lambda X: rf.predict_proba(X)[:, 1], rf, 100)
    lg = load("lgbm")
    variants["LightGBM (600 trees)"] = (allf, lambda X: lg.predict_proba(X)[:, 1], lg, 600)
    xg = load("xgb", cpu=True)
    variants["XGBoost (400 trees, depth 12)"] = (allf, lambda X: xg.predict_proba(X)[:, 1], xg, 400)
    # Compression ideas: keep only 20 RF trees, the first 100 XGBoost rounds, or retrain on the top-10 / top-5 SHAP features.
    # smaller variants
    rf_small = copy.copy(rf)
    rf_small.estimators_ = rf.estimators_[:20]
    rf_small.n_estimators = 20
    variants["RF compressed (20 trees)"] = (allf, lambda X: rf_small.predict_proba(X)[:, 1], rf_small, 20)
    b100 = xg.get_booster()[:100]  # keep first 100 boosting rounds
    xg100 = copy.copy(xg)
    xg100._Booster = b100
    variants["XGBoost compressed (first 100 trees)"] = (allf, lambda X: xg100.predict_proba(X)[:, 1], xg100, 100)
    for k in (10, 5):
        fs = list(rank.index[:k])
        small = M.fit("xgb", {**xgb_params, "n_estimators": 100, "max_depth": 8, "learning_rate": 0.1}, train[fs], train["y_bin"].to_numpy(), "cuda")
        small.set_params(device="cpu")
        variants[f"XGBoost compressed (top-{k} features, 100 trees, depth 8)"] = (fs, (lambda s: lambda X: s.predict_proba(X[list(s.get_booster().feature_names)])[:, 1])(small), small, 100)

    rows = []
    for name, (fs, pred, obj, ntrees) in variants.items():
        Xv, Xt = val[allf], test[allf]
        # Every variant gets: size, speed per 1000 flows, speed per single flow, F1 and detection at 1% false alarms.
        sv, st = pred(Xv), pred(Xt)
        thr = threshold_at_fpr(sv[yv == 0], 0.01)
        tpr, fpr = rate_at_threshold(yt, st, thr)
        row = {"model": name, "features": len(fs), "trees": ntrees,
               "size_MB": size_mb(obj, tmp), "ms_per_1k_flows": latency_ms_per_1k(pred, Xt),
               "ms_single_flow": single_flow_ms(pred, Xt),
               "F1": f1_score(yt, st > 0.5), "PR_AUC_benign": average_precision_score(1 - yt, 1 - st),
               "detect@1%FPR": tpr, "test_fpr": fpr}
        rows.append(row)
        print(row, flush=True)
    tmp.unlink()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "benchmark.csv", index=False)
    print(df.round(4).to_markdown(index=False))


STEPS = {"explain": explain, "benchmark": benchmark}


if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        print("==", step, flush=True)
        STEPS[step]()
