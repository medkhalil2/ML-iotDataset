# MY NOTES - evaluate.py
# Steps 5-6: the ONLY file that reads the test set. Thresholds still come from validation.
# SAY: "test set read once, after the model choice was frozen. No peeking."
# This file also holds my security analysis and robustness checks - probably the part that makes my project different from a standard ML exercise.
"""Steps 5-6 - everything that uses the test set: final evaluation, security analysis, noise diagnosis, IAT ablation.
Thresholds come from validation scores. Run with no arguments for all, or name a step."""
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
from sklearn.metrics import average_precision_score, f1_score

from src import data as P, models as M
from src.data import LABEL_COL, MODELS, PROC, RESULTS, SEED
from src.metrics import (
    best_cost_threshold,
    expected_precision,
    metrics,
    multiclass_metrics,
    plot_confusion,
    plot_curves,
    rate_at_threshold,
    threshold_at_fpr,
)


def final_evaluation():
    """Step 5 - final evaluation on the test set. This is the first and only place the test set is read."""
    out = RESULTS / "test"
    out.mkdir(parents=True, exist_ok=True)
    prep = joblib.load(PROC / "prep.joblib")
    plan, scaler = prep["plan"], prep["scaler"]
    feats = plan.kept
    fidx = {f: i for i, f in enumerate(P.FAMILIES)}
    NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM", "xgb": "XGBoost"}

    splits = {"validation": pd.read_parquet(PROC / "validation.parquet"), "test": pd.read_parquet(PROC / "test.parquet")}
    scores = {s: {"binary": {}, "family": {}} for s in splits}
    for s, df in splits.items():
        Xl = scaler.transform(P.linear_transform(df, plan))
        scores[s]["binary"]["lr"] = joblib.load(MODELS / "lr_binary.joblib").predict_proba(Xl)[:, 1]
        lr8 = joblib.load(MODELS / "lr_family.joblib")
        scores[s]["family"]["lr"] = lr8.predict_proba(Xl)[:, [list(lr8.classes_).index(f) for f in P.FAMILIES]]
        for n in M.NAMES:
            for task in ("binary", "family"):
                scores[s][task][n] = M.score(joblib.load(MODELS / f"{n}_{task}.joblib"), df[feats], task)
    # Scores are saved to scores.npz so the later security analysis doesn't re-run the models.
    # keep the scores, the later steps reuse them
    np.savez_compressed(PROC / "scores.npz", **{f"{s}__{t}__{n}": v for s, d in scores.items() for t, dd in d.items() for n, v in dd.items()})

    test = splits["test"]
    yb, yf = test["y_bin"].to_numpy(), test["family"].map(fidx).to_numpy()
    rows_b, rows_f, per_class = [], [], []
    for n, label in NAMES.items():
        sb = scores["test"]["binary"][n]
        m = metrics(yb, sb)
        rows_b.append({"model": label, **m})
        plot_confusion(yb, (sb >= 0.5).astype(int), [0, 1], out / f"cm_binary_{n}.png", f"{label}, binary (test)", ["benign", "attack"])
        sf = scores["test"]["family"][n].argmax(1)
        mf = multiclass_metrics(yf, sf, list(range(8)))
        rows_f.append({"model": label, **{k: v for k, v in mf.items() if k != "per_class"}})
        for i, fam in enumerate(P.FAMILIES):
            per_class.append({"model": label, "family": fam, **mf["per_class"][i]})
        plot_confusion(yf, sf, list(range(8)), out / f"cm_family_{n}.png", f"{label}, 8 classes (test)", P.FAMILIES)
    plot_curves(yb, {NAMES[n]: scores["test"]["binary"][n] for n in NAMES}, out / "curves_binary.png", "Binary detection, test set")
    tb, tf, tp = pd.DataFrame(rows_b), pd.DataFrame(rows_f), pd.DataFrame(per_class)
    tb.to_csv(RESULTS / "test_binary.csv", index=False)
    tf.to_csv(RESULTS / "test_family.csv", index=False)
    tp.to_csv(RESULTS / "test_family_per_class.csv", index=False)
    print(tb.drop(columns=["tn", "fp", "fn", "tp"]).round(4).to_markdown(index=False))
    print(tb[["model", "tn", "fp", "fn", "tp"]].to_markdown(index=False))
    print(tf.round(4).to_markdown(index=False))
    print(tp.pivot(index="family", columns="model", values="recall").reindex(P.FAMILIES).round(3).to_markdown())


# Security analysis: I don't stop at F1. Five questions below: fixed false-alarm rate, per-attack detection, cost, base rate, noise.
def security_analysis():
    """Step 6 - security analysis: detection at a fixed false-alarm rate, per-attack results, cost, base rate, noise."""
    out = RESULTS / "security"
    out.mkdir(exist_ok=True)
    sc = np.load(PROC / "scores.npz")
    val = pd.read_parquet(PROC / "validation.parquet")
    test = pd.read_parquet(PROC / "test.parquet")
    chosen = json.loads((RESULTS / "chosen.json").read_text())
    best = chosen["binary"]["model"]
    yv, yt = val["y_bin"].to_numpy(), test["y_bin"].to_numpy()
    NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "lgbm": "LightGBM", "xgb": "XGBoost"}
    S = lambda split, n: sc[f"{split}__binary__{n}"]

    # Q1: how many attacks do we catch at 1% and 0.1% false alarms? (threshold chosen on validation, applied to test)
    # detection rate at a fixed false-alarm rate (thresholds from validation)
    rows = []
    for n, label in NAMES.items():
        for fpr in (0.01, 0.001):
            thr = threshold_at_fpr(S("validation", n)[yv == 0], fpr)
            tpr, f = rate_at_threshold(yt, S("test", n), thr)
            rows.append({"model": label, "target_fpr": fpr, "threshold": thr, "test_detection_rate": tpr, "test_fpr": f})
    fixed = pd.DataFrame(rows)
    fixed.to_csv(out / "detection_at_fixed_fpr.csv", index=False)

    # Q2: which attacks are hardest to detect? Bars under 90% are drawn in red.
    # per-attack detection (binary model) and per-attack family accuracy (family model)
    thr1 = threshold_at_fpr(S("validation", best)[yv == 0], 0.01)
    st = S("test", best)
    fam_pred = sc[f"test__family__{chosen['family']['model']}"].argmax(1)
    fam_true = test["family"].map({f: i for i, f in enumerate(P.FAMILIES)}).to_numpy()
    t = test[[LABEL_COL, "family"]].copy()
    t["detect_0.5"], t["detect_1%FPR"], t["family_correct"] = st > 0.5, st > thr1, fam_pred == fam_true
    per = t[t[LABEL_COL] != P.BENIGN].groupby(LABEL_COL).agg(family=("family", "first"), n=("family", "size"),
          detect_default=("detect_0.5", "mean"), detect_at_1pct_fpr=("detect_1%FPR", "mean"), family_correct=("family_correct", "mean"))
    per = per.sort_values("detect_at_1pct_fpr")
    per.to_csv(out / "per_attack.csv")
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(per.index, per["detect_at_1pct_fpr"], color=["#c44" if v < 0.9 else "#48a" for v in per["detect_at_1pct_fpr"]])
    ax.set_xlabel(f"detection rate at 1% false-alarm rate ({NAMES[best]}, test)")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out / "per_attack_detection.png", dpi=130)
    plt.close(fig)

    # Q3: if a missed attack costs 10x, 100x, 1000x a false alarm, where should the threshold be?
    # cost: pick the threshold that minimises FP + c*FN on validation, then evaluate on test
    rows = []
    for ratio in (1, 10, 100, 1000):
        thr = best_cost_threshold(yv, S("validation", best), c_fn=ratio)
        for tag, th in (("cost-optimal", thr), ("default 0.5", 0.5)):
            pred = st > th
            fp, fn = int((pred & (yt == 0)).sum()), int((~pred & (yt == 1)).sum())
            rows.append({"cost_FN/cost_FP": ratio, "threshold_rule": tag, "threshold": th, "FP": fp, "FN": fn, "total_cost": fp + ratio * fn})
    cost = pd.DataFrame(rows)
    cost.to_csv(out / "cost_analysis.csv", index=False)

    # Q4: base rate. In real networks attacks are rare, so the same false-alarm rate gives far lower precision than the test set suggests.
    # base rate: precision of the alerts if attacks are rare
    rows = []
    for fpr in (0.01, 0.001):
        thr = threshold_at_fpr(S("validation", best)[yv == 0], fpr)
        tpr, f = rate_at_threshold(yt, st, thr)
        for prev in (float(yt.mean()), 0.1, 0.01, 0.001):
            rows.append({"target_fpr": fpr, "attack_prevalence": prev, "detection_rate": tpr, "test_fpr": f,
                         "precision": expected_precision(tpr, f, prev), "false_alarms_per_1M_benign_flows": f * 1e6})
    pd.DataFrame(rows).to_csv(out / "base_rate.csv", index=False)

    # Q5: robustness. Random noise only - NOT an adaptive attacker, so I must not claim the model is robust against real evasion.
    # Honest finding: just 5% noise pushes false alarms up a lot; see noise_diagnosis below for why.
    # robustness: random relative noise on a test sample (not an adaptive attacker; threshold fixed on clean validation)
    samp = test.groupby(LABEL_COL, group_keys=False).sample(frac=0.2, random_state=SEED)
    feats = [c for c in samp.columns if c not in (LABEL_COL, "family", "y_bin")]
    cont = [c for c in feats if val[c].nunique() > 10]
    rng = np.random.default_rng(SEED)
    rows = []
    for n in ("rf", "xgb"):
        est = joblib.load(MODELS / f"{n}_binary.joblib")
        if n == "xgb":
            est.set_params(device="cpu")
        thr = threshold_at_fpr(S("validation", n)[yv == 0], 0.01)
        for sigma in (0.0, 0.05, 0.1, 0.2, 0.5):
            X = samp[feats].copy()
            X[cont] = X[cont].to_numpy() * (1 + sigma * rng.standard_normal((len(X), len(cont)))).astype("float32")
            s = M.score(est, X, "binary")
            tpr, f = rate_at_threshold(samp["y_bin"].to_numpy(), s, thr)
            rows.append({"model": NAMES[n], "noise_sigma": sigma, "detection_rate": tpr, "false_alarm_rate": f})
    rob = pd.DataFrame(rows)
    rob.to_csv(out / "noise_robustness.csv", index=False)

    pd.set_option("display.width", 200)
    for name, d in (("fixed FPR", fixed), ("per attack", per), ("cost", cost), ("noise", rob)):
        print(f"\n## {name}\n", d.round(4).to_markdown(index=name == "per attack"))
    print("\n## base rate\n", pd.read_csv(out / "base_rate.csv").round(4).to_markdown(index=False))


# I traced the false-alarm jump to one feature at a time: IAT is the culprit (benign IAT values sit on very specific values).
def noise_diagnosis():
    """Step 6b - why do false alarms jump to about 50% with 5% noise? Add noise to one feature at a time and see."""
    sc = np.load(PROC / "scores.npz")
    val, test = pd.read_parquet(PROC / "validation.parquet"), pd.read_parquet(PROC / "test.parquet")
    feats = [c for c in test.columns if c not in (LABEL_COL, "family", "y_bin")]
    cont = [c for c in feats if val[c].nunique() > 10]
    ben = test[test.y_bin == 0]
    att = test[test.y_bin == 1].sample(20_000, random_state=SEED)
    rng = np.random.default_rng(SEED)
    rows = []
    for n in ("rf", "xgb"):
        est = joblib.load(MODELS / f"{n}_binary.joblib")
        if n == "xgb":
            est.set_params(device="cpu")
        thr = threshold_at_fpr(sc[f"validation__binary__{n}"][val.y_bin.to_numpy() == 0], 0.01)

        def rates(X_b, X_a):
            return (M.score(est, X_b, "binary") > thr).mean(), (M.score(est, X_a, "binary") > thr).mean()

        base_fpr, base_tpr = rates(ben[feats], att[feats])
        rows.append({"model": n, "feature": "(none)", "false_alarm": base_fpr, "detection": base_tpr})
        for f in cont:
            Xb, Xa = ben[feats].copy(), att[feats].copy()
            for X in (Xb, Xa):
                X[f] = X[f].to_numpy() * (1 + 0.05 * rng.standard_normal(len(X))).astype("float32")
            fpr, tpr = rates(Xb, Xa)
            rows.append({"model": n, "feature": f, "false_alarm": fpr, "detection": tpr})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "security" / "noise_per_feature.csv", index=False)
    for n in ("rf", "xgb"):
        print(n); print(d[d.model == n].sort_values("false_alarm", ascending=False).head(8).round(4).to_string(index=False))
    # what do the benign IAT values look like?
    print(ben["IAT"].round(0).value_counts().head(6))
    print("benign IAT>1e8 share:", (ben.IAT > 1e8).mean().round(3), " attack IAT in [8.2e7,8.5e7]:", test[(test.y_bin == 1)].IAT.between(8.2e7, 8.5e7).mean().round(3))


# IAT ablation: retrain with all features, without IAT, and with IAT only. If IAT-only already does well, it is a shortcut
# tied to how the dataset was captured, not necessarily real attack behaviour. SAY this limitation openly.
def iat_ablation():
    """Step 7b - is IAT a shortcut? Retrain XGBoost with all features, without IAT and with IAT only"""
    train, val, test = (pd.read_parquet(PROC / f"{s}.parquet") for s in ("train", "validation", "test"))
    allf = [c for c in train.columns if c not in (LABEL_COL, "family", "y_bin")]
    fidx = {f: i for i, f in enumerate(P.FAMILIES)}
    params = {t: json.loads((RESULTS / "tuning" / f"xgb_{t}.json").read_text())["best_params"] for t in ("binary", "family")}
    variants = {"all features": allf, "without IAT": [c for c in allf if c != "IAT"], "IAT only": ["IAT"]}
    cont_all = [c for c in allf if val[c].nunique() > 10]
    samp = test.groupby(LABEL_COL, group_keys=False).sample(frac=0.2, random_state=SEED)
    rng = np.random.default_rng(SEED)
    rows = []
    for vname, fs in variants.items():
        row = {"variant": vname, "n_features": len(fs)}
        est = M.fit("xgb", params["binary"], train[fs], train["y_bin"].to_numpy(), "cuda")
        est.set_params(device="cpu")
        sv, st = M.score(est, val[fs], "binary"), M.score(est, test[fs], "binary")
        thr = threshold_at_fpr(sv[val["y_bin"].to_numpy() == 0], 0.01)
        yt = test["y_bin"].to_numpy()
        tpr, fpr = rate_at_threshold(yt, st, thr)
        row.update({"bin_pr_auc_benign": average_precision_score(1 - yt, 1 - st), "bin_detect@1%FPR": tpr, "bin_test_fpr": fpr})
        cont = [c for c in fs if c in cont_all]
        for sigma in (0.05, 0.2):
            X = samp[fs].copy()
            if cont:
                X[cont] = X[cont].to_numpy() * (1 + sigma * rng.standard_normal((len(X), len(cont)))).astype("float32")
            tp, fp = rate_at_threshold(samp["y_bin"].to_numpy(), M.score(est, X, "binary"), thr)
            row.update({f"noise{sigma}_detect": tp, f"noise{sigma}_fpr": fp})
        if vname != "IAT only":
            ef = M.fit("xgb", params["family"], train[fs], train["family"].map(fidx).to_numpy(), "cuda")
            pred = ef.predict(test[fs])
            row["family_macro_f1"] = f1_score(test["family"].map(fidx), pred, average="macro")
            rec = pd.Series(pred == test["family"].map(fidx).to_numpy()).groupby(test["family"].to_numpy()).mean()
            row.update({f"recall_{f}": rec[f] for f in P.FAMILIES})
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "security" / "iat_ablation.csv", index=False)
    print(pd.DataFrame(rows).round(4).T.to_markdown())


STEPS = {"final_evaluation": final_evaluation, "security_analysis": security_analysis, "noise_diagnosis": noise_diagnosis, "iat_ablation": iat_ablation}


if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        print("==", step, flush=True)
        STEPS[step]()
