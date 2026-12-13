# MY NOTES - train.py
# Steps 3-4: baselines, then tuning. The test set is NOT touched here (only validation), which keeps my final test result honest.
#the baseline tells me how much the fancy models actually add.
"""Steps 3-4 - baselines, then tuning of random forest, LightGBM and XGBoost. Neither step reads the test set.
Run with no arguments for both, or name a step (baseline, tune)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler

from src import data as P, models as M
from src.data import FAMILIES, LABEL_COL, MODELS, PROC, RESULTS, SEED
from src.metrics import metrics, multiclass_metrics, plot_confusion


def baseline():
    """Step 3 - baselines (majority class and logistic regression), scored on the validation set only."""
    out = RESULTS / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    prep = joblib.load(PROC / "prep.joblib")
    plan, scaler = prep["plan"], prep["scaler"]

    train = pd.read_parquet(PROC / "train.parquet")
    val = pd.read_parquet(PROC / "validation.parquet")
    Xtr = scaler.transform(P.linear_transform(train, plan))
    Xva = scaler.transform(P.linear_transform(val, plan))
    res = {}

    # binary task
    t = time.time()
    # Dumb baseline: always predict "attack". It scores high accuracy because of the imbalance - good example for why accuracy is a bad metric here.
    res["binary_majority"] = metrics(val["y_bin"], np.full(len(val), float(train["y_bin"].mode()[0])))  # predict the majority class (attack) for every flow
    # Logistic regression = my simple, explainable baseline (needs the scaled / log-transformed features).
    lr = LogisticRegression(max_iter=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    lr.fit(Xtr, train["y_bin"])
    score = lr.predict_proba(Xva)[:, 1]
    res["binary_logreg"] = metrics(val["y_bin"], score)
    res["binary_logreg"]["fit_seconds"] = round(time.time() - t, 1)
    joblib.dump(lr, MODELS / "lr_binary.joblib")
    plot_confusion(val["y_bin"], (score >= 0.5).astype(int), [0, 1], out / "cm_binary_logreg.png", "Logistic regression, binary (validation)")
    print("binary done", time.time() - t, flush=True)

    # 8-class task
    t = time.time()
    maj = train["family"].mode()[0]
    res["family_majority"] = multiclass_metrics(val["family"], [maj] * len(val), P.FAMILIES)
    lr8 = LogisticRegression(max_iter=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    lr8.fit(Xtr, train["family"])
    pred = lr8.predict(Xva)
    res["family_logreg"] = multiclass_metrics(val["family"], pred, P.FAMILIES)
    res["family_logreg"]["fit_seconds"] = round(time.time() - t, 1)
    joblib.dump(lr8, MODELS / "lr_family.joblib")
    plot_confusion(val["family"], pred, P.FAMILIES, out / "cm_family_logreg.png", "Logistic regression, 8 classes (validation)")

    (RESULTS / "baseline.json").write_text(json.dumps(res, indent=1))
    b = pd.DataFrame({k: {m: v for m, v in d.items() if m in ("precision", "recall", "f1", "pr_auc_attack", "pr_auc_benign", "roc_auc", "fpr")}
                      for k, d in res.items() if k.startswith("binary")}).round(4)
    print(b.to_markdown())
    f = pd.DataFrame({k: {m: v for m, v in d.items() if m != "per_class" and m != "fit_seconds"} for k, d in res.items() if k.startswith("family")}).round(4)
    print(f.to_markdown())
    print(pd.DataFrame(res["family_logreg"]["per_class"]).T.round(4).to_markdown())


def tune():
    """Step 4 - tune random forest, LightGBM and XGBoost on a 500k-row subsample, then refit the best setting on all of train."""
    tasks = ["binary", "family"]
    tdir = RESULTS / "tuning"
    tdir.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    train = pd.read_parquet(PROC / "train.parquet")
    sub = pd.read_parquet(PROC / "train_subsample.parquet")
    val = pd.read_parquet(PROC / "validation.parquet")
    feats = [c for c in train.columns if c not in (LABEL_COL, "family", "y_bin")]
    fidx = {f: i for i, f in enumerate(FAMILIES)}


    def target(df, task):
        return df["y_bin"].to_numpy() if task == "binary" else df["family"].map(fidx).to_numpy()


    # Tuning on only a third of validation to save time; the final fits are then scored on the full validation set.
    # tune on a third of validation to save time; score the final fits on all of it
    val_tune = val.groupby(LABEL_COL, group_keys=False).sample(frac=0.34, random_state=SEED)

    # XGBoost on my GPU if CUDA works, otherwise CPU. The tiny fit is just a probe.
    # use the GPU for XGBoost when there is one
    try:
        xgb.XGBClassifier(device="cuda", tree_method="hist", n_estimators=2).fit(np.random.rand(50, 3), np.arange(50) % 2)
        device = "cuda"
    except xgb.core.XGBoostError:
        device = "cpu"
    print("xgboost device:", device, flush=True)

    for task in tasks:
        ys, yvt, yv, yt = target(sub, task), target(val_tune, task), target(val, task), target(train, task)
        for name in M.NAMES:
            # Resumable: if a model's JSON already exists, skip it, so an interrupted ~1.5 h run can restart without redoing finished tuning.
            done = tdir / f"{name}_{task}.json"
            if done.exists():
                print("skip", name, task, flush=True)
                continue
            trials = []
            # Random search (not grid): same budget explores more of the space. Each trial trains on the 500k subsample.
            for i, params in enumerate(ParameterSampler(M.SPACES[name], M.N_ITER[name], random_state=SEED)):
                t = time.time()
                est = M.fit(name, params, sub[feats], ys, device)
                sc = M.selection_score(task, yvt, M.score(est, val_tune[feats], task))
                trials.append({"params": params, "val_score": sc, "seconds": round(time.time() - t, 1)})
                print(f"{task} {name} trial {i}: {sc:.4f} ({trials[-1]['seconds']}s) {params}", flush=True)
            best = max(trials, key=lambda r: r["val_score"])
            t = time.time()
            # Best setting is re-trained on the FULL train set, then saved to results/models/.
            est = M.fit(name, best["params"], train[feats], yt, device)
            fit_s = round(time.time() - t, 1)
            full = M.selection_score(task, yv, M.score(est, val[feats], task))
            joblib.dump(est, MODELS / f"{name}_{task}.joblib")
            done.write_text(json.dumps({"model": name, "task": task, "trials": trials, "best_params": best["params"],
                                        "val_score_subsample_tuning": best["val_score"], "val_score_full_train": full,
                                        "full_fit_seconds": fit_s, "device": device if name == "xgb" else "cpu"}, indent=1))
            print(f"== {task} {name}: best tuning {best['val_score']:.4f}, full-train validation {full:.4f} ({fit_s}s)", flush=True)

    # Model selection uses validation scores only. The winner per task is frozen in chosen.json BEFORE I ever look at test.
    # pick the best model per task (validation scores only)
    rows, chosen = [], {}
    for task in ("binary", "family"):
        cand = [json.loads(p.read_text()) for p in tdir.glob(f"*_{task}.json")]
        if len(cand) < len(M.NAMES):
            continue
        for c in cand:
            rows += [{"task": task, "model": c["model"], **t["params"], "val_score": t["val_score"]} for t in c["trials"]]
        top = max(cand, key=lambda c: c["val_score_full_train"])
        chosen[task] = {"model": top["model"], "params": top["best_params"], "val_score": top["val_score_full_train"],
                        "criterion": "PR-AUC(benign)" if task == "binary" else "macro-F1",
                        "all": {c["model"]: c["val_score_full_train"] for c in cand}}
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS / "tuning.csv", index=False)
        (RESULTS / "chosen.json").write_text(json.dumps(chosen, indent=1))
        print(json.dumps(chosen, indent=1))

    # Learning curve: does the model still improve with more data, or has it plateaued? (useful answer to "would more data help?")
    # learning curve of the chosen model: validation score vs share of train
    if len(chosen) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        lc = []
        for ax, task in zip(axes, ("binary", "family")):
            c = chosen[task]
            pts = []
            for frac in (0.01, 0.03, 0.1, 0.3):
                part = train.groupby(LABEL_COL, group_keys=False).sample(frac=frac, random_state=SEED)
                est = M.fit(c["model"], c["params"], part[feats], target(part, task), device)
                pts.append((frac, M.selection_score(task, target(val, task), M.score(est, val[feats], task))))
            pts.append((1.0, c["val_score"]))
            lc += [{"task": task, "model": c["model"], "train_fraction": f, "val_score": s} for f, s in pts]
            ax.plot(*zip(*pts), "o-")
            ax.set_xscale("log")
            ax.set_xlabel("fraction of train set")
            ax.set_ylabel(c["criterion"] + " (validation)")
            ax.set_title(f"{c['model']} - {task}")
            ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "learning_curve.png", dpi=130)
        pd.DataFrame(lc).to_csv(RESULTS / "learning_curve.csv", index=False)


STEPS = {"baseline": baseline, "tune": tune}


if __name__ == "__main__":
    for step in sys.argv[1:] or STEPS:
        print("==", step, flush=True)
        STEPS[step]()
