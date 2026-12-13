# MY NOTES - metrics.py
# Evaluation helpers. Accuracy would be misleading here (97% attacks), so I report precision, recall, F1,
# PR-AUC, ROC-AUC, confusion matrices, and security-style numbers (detection rate at a fixed false-alarm rate).
"""Metrics, plots and security operating-point helpers. Binary: 1 = attack (positive), 0 = benign.
An alert is raised when the attack score is above a threshold."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score,
                             roc_auc_score)


# ---- metrics and plots
# fpr = false-alarm rate = benign flows wrongly flagged. In a SOC, too many false alarms is what makes a detector unusable.
def metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """Binary metrics from attack scores. PR-AUC is given for both classes because attacks
    are ~97% of rows, which makes PR-AUC(attack) uninformative."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc_attack": average_precision_score(y_true, y_score),
        "pr_auc_benign": average_precision_score(1 - y_true, 1 - y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def multiclass_metrics(y_true, y_pred, labels) -> dict:
    """Macro/weighted metrics plus per-class precision/recall/F1/support."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "per_class": {l: {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                      for l, a, b, c, d in zip(labels, p, r, f, s)},
    }


def plot_confusion(y_true, y_pred, labels, path, title: str, names=None) -> None:
    """Confusion matrix: counts annotated, colour = row-normalised (per-class recall)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * n), max(4, 0.8 * n)))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    names = names or labels
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(y_true, scores: dict, path, title: str) -> None:
    """ROC (attack positive) and precision-recall of the benign (minority) class, one line per model."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    y_true = np.asarray(y_true)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        a.plot(fpr, tpr, label=name)
        p, r, _ = precision_recall_curve(1 - y_true, 1 - np.asarray(s))
        b.plot(r, p, label=name)
    a.set(xscale="log", xlim=(1e-5, 1), xlabel="false-positive rate (log)", ylabel="detection rate (recall)", title="ROC (attack = positive)")
    b.set(xlabel="recall (benign)", ylabel="precision (benign)", title="PR curve, benign class")
    for ax in (a, b):
        ax.grid(alpha=.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# SAY: "a security team doesn't ask for F1, it asks: how many attacks do I catch if I accept 1% false alarms?"
# I pick the threshold on VALIDATION benign scores and then apply it to test, so the test set never chooses anything.
# ---- security operating points
def threshold_at_fpr(benign_scores, fpr: float) -> float:
    """Smallest threshold whose false-positive rate on these benign scores is <= fpr (alert if score > thr)."""
    return float(np.quantile(np.asarray(benign_scores), 1.0 - fpr, method="higher"))


def rate_at_threshold(y_true, y_score, thr: float) -> tuple[float, float]:
    """(detection rate, false-positive rate) when alerting on score > thr."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    return float((y_score[y_true == 1] > thr).mean()), float((y_score[y_true == 0] > thr).mean())


def recall_at_fpr(y_true, y_score, fpr: float) -> float:
    """Detection rate at a fixed false-alarm rate, threshold chosen on the same data."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    thr = threshold_at_fpr(y_score[y_true == 0], fpr)
    return rate_at_threshold(y_true, y_score, thr)[0]


# Base-rate argument: even a small false-alarm rate gives many false alerts when real attacks are rare (precision collapses).
def expected_precision(tpr: float, fpr: float, attack_prevalence: float) -> float:
    """Precision of an alert stream if a fraction `attack_prevalence` of flows are attacks."""
    tp, fp = tpr * attack_prevalence, fpr * (1.0 - attack_prevalence)
    return tp / (tp + fp) if tp + fp else 0.0


# Cost-based threshold: a missed attack (FN) usually costs more than a false alarm (FP), so I search the threshold that minimises FP + c*FN.
def best_cost_threshold(y_true, y_score, c_fn: float, c_fp: float = 1.0) -> float:
    """Threshold minimising c_fp*FP + c_fn*FN, searched over the observed score values."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    ben, att = np.sort(y_score[y_true == 0]), np.sort(y_score[y_true == 1])
    cand = np.unique(np.quantile(y_score, np.linspace(0, 1, 2001), method="lower"))
    fp = len(ben) - np.searchsorted(ben, cand, side="right")  # benign with score > thr
    fn = np.searchsorted(att, cand, side="right")  # attacks with score <= thr
    return float(cand[np.argmin(c_fp * fp + c_fn * fn)])
