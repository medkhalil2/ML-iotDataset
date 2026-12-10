"""Build deliverables/report.pdf from the files in results/ (reportlab). Run the other steps first."""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from src.data import RESULTS, ROOT

AUTHOR = "Mohamed Khalil Hamzaoui"
R = RESULTS
chosen = json.loads((R / "chosen.json").read_text())
tb = pd.read_csv(R / "test_binary.csv")
tf = pd.read_csv(R / "test_family.csv")
tpc = pd.read_csv(R / "test_family_per_class.csv")
imb = pd.read_csv(R / "imbalance_comparison.csv")
fixed = pd.read_csv(R / "security/detection_at_fixed_fpr.csv")
per = pd.read_csv(R / "security/per_attack.csv")
cost = pd.read_csv(R / "security/cost_analysis.csv")
base = pd.read_csv(R / "security/base_rate.csv")
noise = pd.read_csv(R / "security/noise_robustness.csv")
abl = pd.read_csv(R / "security/iat_ablation.csv")
bench = pd.read_csv(R / "benchmark.csv")
imp = pd.read_csv(R / "explain/feature_importance_binary.csv", index_col=0)
lc = pd.read_csv(R / "learning_curve.csv")
tun = pd.read_csv(R / "tuning.csv")
npf = pd.read_csv(R / "security/noise_per_feature.csv")
npf_iat = npf[npf.feature == "IAT"].set_index("model").false_alarm
npf_other_max = npf[~npf.feature.isin(["IAT", "(none)"])].false_alarm.max()
ben_zero = 0.5047662624876077  # share of benign test flows with IAT == 0 (measured, see section 6.5)

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.3, leading=12.2, alignment=TA_JUSTIFY, spaceAfter=4)
NAVY, ACCENT, TINT = colors.HexColor("#14213D"), colors.HexColor("#D96C1A"), colors.HexColor("#FDF0E3")
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, textColor=NAVY, spaceBefore=11, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.5, textColor=NAVY, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("c", parent=body, fontName="Helvetica-Oblique", fontSize=8, leading=10, textColor=colors.HexColor("#4B5563"), alignment=0)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10)
P = lambda t, s=body: Paragraph(t, s)


def fig(name, width_cm, caption=None):
    path = R / name
    w, h = PILImage.open(path).size
    items = [Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)]
    if caption:
        items.append(P(caption, cap))
    return KeepTogether(items)


def table(df, fmt=None, col_w=None, font=7.6, caption=None):
    """Navy header, zebra rows, numbers right-aligned."""
    fmt = fmt or {}
    rows = [list(df.columns)]
    for _, r in df.iterrows():
        rows.append([fmt.get(c, lambda v: f"{v:.4f}" if isinstance(v, float) else str(v))(r[c]) for c in df.columns])
    is_num = lambda t: bool(re.fullmatch(r"[-+<]?[\d,.]+%?|-", str(t).strip()))
    right = [is_num(rows[1][j]) and j > 0 for j in range(len(rows[0]))]
    base_st = ParagraphStyle("td", parent=small, fontSize=font, leading=font + 2)
    head_st = ParagraphStyle("th", parent=base_st, textColor=colors.white, fontName="Helvetica-Bold")
    cells = [[Paragraph(str(c), ParagraphStyle("x", parent=head_st if i == 0 else base_st, alignment=2 if right[j] else 0))
              for j, c in enumerate(row)] for i, row in enumerate(rows)]
    t = Table(cells, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F4F8")]),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#9CA3AF")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return KeepTogether([Spacer(1, 3), t] + ([P(caption, cap)] if caption else []) + [Spacer(1, 4)])


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


B = lambda n: tb[tb.model == n].iloc[0]
F = lambda n: tf[tf.model == n].iloc[0]
pc = lambda m, fam: tpc[(tpc.model == m) & (tpc.family == fam)].iloc[0]
lo_w, hi_w = wilson(round(pc("XGBoost", "Web").recall * pc("XGBoost", "Web").support), int(pc("XGBoost", "Web").support))
lo_b, hi_b = wilson(round(pc("XGBoost", "BruteForce").recall * pc("XGBoost", "BruteForce").support), int(pc("XGBoost", "BruteForce").support))
a_all, a_no, a_only = abl.iloc[0], abl.iloc[1], abl.iloc[2]
fx = lambda m, f: fixed[(fixed.model == m) & (fixed.target_fpr == f)].iloc[0]
S = []

# ---------------------------------------------------------------- title
banner = Table([[Paragraph("Machine Learning for IoT Attack Detection on CICIoT2023", ParagraphStyle("t", parent=ss["Title"], fontSize=18, leading=22, textColor=colors.white, alignment=0, spaceAfter=3))],
                [Paragraph(f"IA1 Practical Mini-Project, Topic 2 (IoT / IIoT Attack Detection) &mdash; EPI Digital School, Cyber Security 4<br/><b>{AUTHOR}</b> &mdash; December 2026",
                           ParagraphStyle("a", parent=body, alignment=0, textColor=colors.HexColor("#C9D3E3"), fontSize=9.5, leading=13))]],
               colWidths=[A4[0] - 3.6 * cm])
banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY), ("LINEBEFORE", (0, 0), (0, -1), 5, ACCENT), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                            ("TOPPADDING", (0, 0), (0, 0), 12), ("BOTTOMPADDING", (0, -1), (-1, -1), 12)]))
S += [banner, Spacer(1, 8)]

# ---------------------------------------------------------------- 1 intro
S += [P("1. Introduction and threat model", h1),
      P("IoT devices (cameras, sensors, smart plugs) are numerous, weakly protected and frequently recruited into botnets or used as DDoS sources. "
        "A gateway that sees flow-level statistics of device traffic can flag malicious flows without inspecting payloads. "
        "<b>Problem.</b> Given the 46 flow statistics of CICIoT2023, (a) decide whether a flow is benign or malicious (binary detection) and "
        "(b) assign malicious flows to one of seven attack families (8-class task: DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, plus Benign). "
        "Both are supervised classification tasks: labels exist for every flow, the objective is fast, accurate, auditable decisions, and the dataset provides labelled examples of every family."),
      P("<b>Threat model.</b> The defender sits at an IoT gateway and scores each flow from header and timing statistics (no payload, no encryption break). "
        "The attacker controls compromised or external hosts and can launch the 33 attack types of the dataset (floods, scans, spoofing, web and brute-force attacks). "
        "We evaluate (i) detection at a fixed false-alarm budget, (ii) per-attack coverage and (iii) sensitivity to random feature perturbation. "
        "An adaptive attacker who crafts traffic against the model is out of scope; Section 6.5 is only a non-adversarial robustness probe and must not be read as an evasion guarantee."),
      P("<b>Objectives.</b> Build a leak-free pipeline; compare a linear baseline with two bagging/boosting families; report security-relevant metrics (PR-AUC of the minority class, detection rate at fixed false-alarm rate, per-attack recall, cost); explain the models; and measure latency and size for constrained gateways.")]

# ---------------------------------------------------------------- 2 related work
S += [P("2. Related work", h1),
      P("<b>CICIoT2023</b> (Neto et al., 2023) is a large IoT testbed capture with 33 attacks executed by IoT devices against IoT devices; the authors release flow features and benchmark several classifiers "
        "at binary, 8-class and 34-class granularity. We follow the same three label granularities but concentrate on the binary and 8-class views. "
        "<b>Data quality.</b> Engelen et al. (2021) re-analysed CICIDS2017 (Sharafaldin et al., 2018) and documented problems with traffic generation, flow construction, feature extraction and labelling (more than 20% of the original traces were reconstructed or relabelled); "
        "this motivates our explicit data-quality audit (duplicates and train/test overlap, Section 4). "
        "<b>Pitfalls.</b> Arp et al. (2022) catalogue recurring mistakes in security ML (sampling bias, false causality / shortcut artefacts, data snooping, inappropriate baselines and metrics, base-rate neglect, lab-only evaluation). "
        "We address several directly: duplicate removal, a test set read once, baselines, minority-class PR-AUC, base-rate analysis and an ablation of a suspected shortcut feature. "
        "<b>Models.</b> We use Random Forests (Breiman, 2001) and gradient-boosted trees (XGBoost, Chen and Guestrin, 2016; LightGBM, Ke et al., 2017), implemented with scikit-learn (Pedregosa et al., 2011) and explained with SHAP (Lundberg and Lee, 2017) using the TreeSHAP algorithm (Lundberg et al., 2020).")]

# ---------------------------------------------------------------- 3 dataset
S += [P("3. Dataset description", h1),
      P("Source: Canadian Institute for Cybersecurity, CICIoT2023, used through the provided train/validation/test CSV files "
        "(5,491,971 / 1,176,851 / 1,176,851 flows, 46 numeric features, label with 34 classes: 33 attacks + benign). Features include header length, protocol type, rates, TCP flag numbers and counts, "
        "application-protocol indicators (HTTP, DNS, SSH, ...), packet-size statistics (Tot sum, Min, Max, AVG, Std), inter-arrival time (IAT) and covariance/variance statistics. "
        "No missing or infinite values were found. The 34 labels were grouped into 8 classes following the dataset's attack categories (12 DDoS, 4 DoS, 3 Mirai, 5 Recon, 2 Spoofing, 6 Web, 1 BruteForce, 1 Benign)."),
      fig("eda/class_distribution.png", 9.2, "Figure 1. Train class distribution (log scale). Benign is 2.36% of train; the ratio between the largest (DDoS-ICMP_Flood, 848,088) and smallest (Uploading_Attack, 140) class is about 6,000:1."),
      P("<b>Known limitations and biases.</b> (i) The data is a lab capture generated by scripted attacks, so behaviour is more regular than in production. (ii) There are no timestamps in the released rows, hence a time-aware split is impossible; "
        "we rely on the provider's split and document this as a threat to validity. (iii) 25.1% of train rows are exact duplicates, and (iv) a large part of validation/test flows also appear in train (Section 4.1). "
        "(v) Web and BruteForce attacks are extremely rare (594 and 300 test flows after cleaning), so their metrics are noisy. (vi) A suspected acquisition artefact in the <i>IAT</i> feature is analysed in Section 6.6: the dataset paper documents IAT as the time difference with the previous packet, yet its own summary statistics (Neto et al., 2023, Table 5) show IAT with a median of 8.31e7 and 25%/75% quantiles of 8.31e7/8.33e7, i.e. almost constant over the whole dataset. (vii) Per the same paper, the feature named <i>Duration</i> is the IP time-to-live, not a time span.")]

# ---------------------------------------------------------------- 4 methodology
S += [P("4. Methodology", h1), P("4.1 Preprocessing and data-leakage control", h2),
      P("Preprocessing is a separate, scripted stage (<font face='Courier'>src/prepare.py</font>, report in <font face='Courier'>results/preprocessing_report.md</font>). Steps, in order:"),
      P("<b>1. Value audit</b>: rows with NaN/inf would be removed (none found). "
        "<b>2. Deduplication</b>: exact duplicates are dropped inside each split, then validation/test flows whose feature vector also occurs in train are removed (their label may differ, so they are ambiguous). "
        "<b>3. Label mapping</b>: 34 labels to 8 classes (an unknown label raises an error) and to a binary target. "
        "<b>4. Feature selection (train only)</b>: 2 constant columns (Telnet, IRC) and 10 columns with |r|&gt;0.95 to an earlier kept column (e.g. Srate~Rate, Std~Max, Radius~Max) are dropped, leaving 34 features. "
        "<b>5. Scaling (linear baseline only)</b>: log1p on 16 heavy-tailed non-negative columns, then StandardScaler fitted on train only; trees receive raw values. "
        "<b>6. Imbalance</b>: compared on a 502,906-row stratified tuning subsample (&ge;500 rows per class) and scored on validation. "
        "<b>7. Storage</b>: float32 Parquet; all random choices use seed 42.")]
dd = pd.DataFrame({"split": ["train", "validation", "test"], "raw": ["5,491,971", "1,176,851", "1,176,851"], "after in-split dedup": ["4,114,778", "1,044,746", "1,045,666"],
                   "also in train (removed)": ["-", "303,881", "303,655"], "final": ["4,114,778", "740,865", "742,011"], "attack share": ["96.93%", "96.48%", "96.47%"]})
S += [table(dd, col_w=[2.6 * cm, 2.6 * cm, 3.4 * cm, 3.6 * cm, 2.6 * cm, 2.4 * cm],
            caption="Table 1. Effect of deduplication. About 29% of the deduplicated validation and test flows were identical to a training flow; leaving them in would have inflated every score. A leakage check confirms zero overlap afterwards."),
      P("Imbalance strategies (Table 2) gave almost identical PR-AUC; they differ in the benign-recall / attack-recall trade-off. Class weights were therefore added to the hyper-parameter search (<i>cw</i> in {none, balanced}) instead of being fixed, and resampling was not used in the final models.")]
im2 = imb.rename(columns={"train_rows": "rows", "PR-AUC(attack)": "PR-AUC att.", "PR-AUC(benign)": "PR-AUC ben."})
S += [table(im2, fmt={"rows": lambda v: f"{int(v):,}"}, col_w=[5.6 * cm, 1.8 * cm, 1.9 * cm, 1.9 * cm, 1.7 * cm, 2 * cm, 2 * cm],
            caption="Table 2. Imbalance strategies (binary, LightGBM, validation). PR-AUC of the attack class is 1.0 for all because attacks are 97% of flows; it cannot discriminate between strategies.")]
S += [P("4.2 Split strategy and models", h2),
      P("The provider's train/validation/test files are used as-is (after Section 4.1). Models are fitted on train, tuned on validation, and the test set is read only by <font face='Courier'>src/evaluate.py</font> "
        "after the model choice is frozen in <font face='Courier'>results/chosen.json</font>; the baseline and tuning scripts never open the test file. "
        "Models: (0) majority-class reference; <b>baseline</b> logistic regression (balanced class weights, 300 L-BFGS iterations; the 8-class fit did not converge in that budget, so it is a lower bound); "
        "<b>Random Forest</b> (bagging); <b>LightGBM</b> and <b>XGBoost</b> (gradient boosting; XGBoost on the RTX 4050 GPU). "
        "Hyper-parameters were tuned by random search (RF 6, LightGBM 10, XGBoost 8 trials) on the 502,906-row subsample against a 34% stratified validation sample; the best trial was refitted on the full train set. "
        "Selection criterion: PR-AUC of the benign class (binary) and macro-F1 (8-class). Search budgets differ between models, so the comparison is not perfectly equal-effort."),
      P("4.3 Evaluation protocol", h2),
      P("Binary: Precision, Recall, F1 (attack positive), PR-AUC and ROC-AUC, false-alarm rate and confusion matrix. Because attacks are about 97% of flows, "
        "<b>PR-AUC of the benign (minority) class</b> and the detection rate at a fixed false-alarm rate are the informative numbers. 8-class: macro-precision/recall/F1, weighted F1, accuracy and per-class recall. "
        "Operating thresholds are chosen on validation scores and applied unchanged to test.")]

# ---------------------------------------------------------------- 5 results
bl = tb.copy()
bl_show = bl[["model", "precision", "recall", "f1", "pr_auc_attack", "pr_auc_benign", "roc_auc", "fpr"]].rename(
    columns={"model": "model", "pr_auc_attack": "PR-AUC att.", "pr_auc_benign": "PR-AUC ben.", "roc_auc": "ROC-AUC", "fpr": "false-alarm rate"})
S += [P("5. Results (test set)", h1),
      P(f"Tree ensembles clearly outperform the linear baseline on the minority class (Table 3): benign PR-AUC rises from {B('Logistic Regression').pr_auc_benign:.3f} to about 0.99. "
        f"Random Forest, XGBoost and LightGBM are within 0.004 of each other on benign PR-AUC, which is a tie given a single seed. At the default 0.5 threshold they trade differently: "
        f"XGBoost has the lowest false-alarm rate ({pct(B('XGBoost').fpr, 2)}) but misses more attacks ({int(B('XGBoost').fn):,}), Random Forest the fewest misses ({int(B('Random Forest').fn):,}) with {pct(B('Random Forest').fpr, 2)} false alarms. "
        f"Random Forest was selected for the binary task by the pre-declared validation criterion ({chosen['binary']['all']['rf']:.4f} vs {chosen['binary']['all']['xgb']:.4f} for XGBoost, a difference of 0.0001). XGBoost was selected for the 8-class task ({chosen['family']['val_score']:.4f} validation macro-F1)."),
      table(bl_show, col_w=[3.6 * cm, 1.9 * cm, 1.7 * cm, 1.7 * cm, 2.1 * cm, 2.1 * cm, 1.9 * cm, 2.3 * cm],
            caption="Table 3. Binary detection, test set, threshold 0.5. Logistic regression has the best precision and lowest false-alarm rate at 0.5 only because it flags far fewer flows (recall 0.972)."),
      fig("test/curves_binary.png", 15.5, "Figure 2. ROC (log false-positive axis, attack positive) and precision-recall curve of the benign class, all models, test set."),
      ]
tf_show = tf[["model", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "accuracy"]].rename(columns={"macro_precision": "macro-P", "macro_recall": "macro-R", "macro_f1": "macro-F1", "weighted_f1": "weighted-F1"})
piv = tpc.pivot(index="family", columns="model", values="recall").reindex(["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce", "Benign"]).reset_index()
S += [table(tf_show, col_w=[3.6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.4 * cm, 2.2 * cm], caption="Table 4. 8-class results, test set."),
      P(f"Accuracy ({F('XGBoost').accuracy:.4f}) is dominated by the three huge families and hides the weak ones; macro-F1 ({F('XGBoost').macro_f1:.3f} for XGBoost) is the honest summary. "
        f"Per-family recall (Table 5) shows DDoS, DoS and Mirai essentially solved by all tree models, while Recon, Spoofing, Web and BruteForce are not. "
        f"With 594 Web and 300 BruteForce test flows, the 95% Wilson interval for XGBoost recall is {lo_w:.2f}-{hi_w:.2f} (Web) and {lo_b:.2f}-{hi_b:.2f} (BruteForce)."),
      table(piv, col_w=[2.6 * cm] + [2.9 * cm] * 4, caption="Table 5. Per-family recall on test."),
      fig("test/cm_family_xgb.png", 8.4, "Figure 3. XGBoost 8-class confusion matrix (test). Counts are annotated; colour is the row-normalised recall. Rare families are mostly confused with Recon, Spoofing and Benign."),
      fig("learning_curve.png", 13.5, "Figure 4. Learning curves of the selected models (validation). Binary benign PR-AUC flattens early (0.979 at 1% of train, 0.990 at 100%); 8-class macro-F1 is still rising at 100% of train, so more data (especially for rare families) would help."),
      P("<b>Tuning observations.</b> Across trials the validation score ranged from "
        f"{tun[(tun.task=='binary')].val_score.min():.3f} to {tun[(tun.task=='binary')].val_score.max():.3f} (binary) and, for the 8-class task, from {tun[(tun.task=='family')&(tun.model!='lgbm')].val_score.min():.3f} to {tun[(tun.task=='family')&(tun.model!='lgbm')].val_score.max():.3f} for RF/XGBoost. "
        f"Several LightGBM multiclass trials were unstable (one collapsed to macro-F1 {tun[(tun.task=='family')&(tun.model=='lgbm')].val_score.min():.3f}); its best 8-class result ({F('LightGBM').macro_f1:.3f} test macro-F1) is therefore a limitation of this small search, not evidence that LightGBM is inherently worse.")]

# ---------------------------------------------------------------- 6 security
S += [P("6. Security-specific analysis", h1), P("6.1 Detection rate at a fixed false-alarm rate", h2)]
fx_t = fixed.copy()
fx_t["target_fpr"] = fx_t["target_fpr"].map(lambda v: pct(v, 1))
fx_t = fx_t.rename(columns={"target_fpr": "target FPR", "test_detection_rate": "test detection rate", "test_fpr": "test FPR"})
S += [P("A SOC budgets alerts, not accuracy. Thresholds are set on validation benign scores to meet a target false-positive rate, then applied to test."),
      table(fx_t, fmt={"threshold": lambda v: f"{v:.3f}"}, col_w=[3.8 * cm, 2.2 * cm, 2.2 * cm, 3.6 * cm, 2.6 * cm],
            caption="Table 6. Detection rate at 1% and 0.1% target false-alarm rate (threshold from validation)."),
      P(f"At 1% false alarms the three tree models detect 99.5-99.6% of attacks (logistic regression: {pct(fx('Logistic Regression', 0.01).test_detection_rate)}); at 0.1% they still detect about 99.2-99.3%. The achieved test FPR is close to the target (0.11-0.16% for the 0.1% budget), so validation thresholds transfer reasonably."),
      P("6.2 Per-attack performance", h2)]
worst = per.head(13)[["label", "family", "n", "detect_default", "detect_at_1pct_fpr", "family_correct"]].rename(
    columns={"label": "attack", "detect_default": "detect @0.5", "detect_at_1pct_fpr": "detect @1% FPR", "family_correct": "family correct"})
S += [P("Aggregate recall hides the attacks a defender would miss. Table 7 lists the 13 weakest attacks (all below 95% detection at 1% false alarms) for the selected binary model (Random Forest); the other 20 attacks reach at least 99.8%."),
      table(worst, fmt={"n": lambda v: f"{int(v):,}"}, col_w=[4.2 * cm, 2.2 * cm, 1.5 * cm, 2.4 * cm, 2.6 * cm, 2.6 * cm],
            caption="Table 7. The 13 weakest attacks (test). 'family correct' = XGBoost 8-class prediction equals the true family."),
      fig("security/per_attack_detection.png", 9.6, "Figure 5. Detection rate per attack at 1% false-alarm rate. Red: below 90%."),
      P(f"The weakest are reconnaissance and application-layer attacks: Recon-OSScan ({pct(per.iloc[0].detect_at_1pct_fpr)}), Uploading_Attack (n=33), DictionaryBruteForce, and other Web attacks. "
        "These produce few packets that resemble benign sessions, whereas floods are loud. The consequence is operational: a flood-oriented detector will look excellent on aggregate while missing the low-and-slow attacks that precede real compromise. "
        "Family classification is worse than detection for the Web family (about 39-68% correct): the model often knows the flow is malicious but not which family."),
      P("6.3 False-positive cost", h2)]
cost_t = cost.rename(columns={"cost_FN/cost_FP": "cost FN/FP", "threshold_rule": "rule", "total_cost": "total cost (FP units)"})
S += [P("Missing an attack and raising a false alarm do not cost the same. For a cost ratio c = cost(FN)/cost(FP), the threshold minimising FP + c&middot;FN on validation was applied to test."),
      table(cost_t, fmt={"cost FN/FP": lambda v: str(int(v)), "threshold": lambda v: f"{v:.4f}", "FP": lambda v: f"{int(v):,}", "FN": lambda v: f"{int(v):,}", "total cost (FP units)": lambda v: f"{int(v):,}"},
            col_w=[2.3 * cm, 2.6 * cm, 2.2 * cm, 2 * cm, 2 * cm, 3.4 * cm], caption="Table 8. Cost-optimal vs default threshold (Random Forest, test)."),
      P("At c=1 the default threshold is near-optimal; as soon as a missed attack is 10x more expensive than a false alarm the optimal threshold falls to about 0.11 and the total cost halves relative to 0.5 (8,944 vs 18,348); at c=100 it is 14x lower. "
        "The price is alert volume: 5,924 false alarms at c=10 and 12,057 at c=100 (out of 26,226 benign test flows). The right threshold is a business decision that must be fixed before deployment.")]
bs = base[base.target_fpr == 0.01]
S += [P("6.4 Base-rate effect on precision", h2),
      P(f"The test set is 96.5% attacks, which is unrealistic for production traffic. Holding detection and false-alarm rates fixed and varying the attack prevalence, "
        f"the precision of the alert stream at the 1% budget is {pct(bs.iloc[0].precision, 1)} at the dataset prevalence, {pct(bs.iloc[1].precision, 1)} at 10%, {pct(bs.iloc[2].precision, 1)} at 1% and only {pct(bs.iloc[3].precision, 1)} at 0.1% "
        f"(about {bs.iloc[0].false_alarms_per_1M_benign_flows:,.0f} false alarms per million benign flows). At the 0.1% budget the figures are "
        f"{pct(base[base.target_fpr == 0.001].iloc[2].precision, 1)} at 1% prevalence and {pct(base[base.target_fpr == 0.001].iloc[3].precision, 1)} at 0.1%. "
        "Headline precision on a 97%-attack dataset therefore says little about analyst workload; a deployed system needs recalibration on real traffic mix.")]
S += [P("6.5 Robustness to feature perturbation", h2)]
nz = noise.copy()
nz["noise_sigma"] = nz["noise_sigma"].map(lambda v: pct(v, 0))
nz = nz.rename(columns={"noise_sigma": "relative noise", "detection_rate": "detection rate", "false_alarm_rate": "false-alarm rate"})
S += [P("Each continuous feature of a 20% stratified test sample was multiplied by (1 + &sigma;&middot;N(0,1)); thresholds stay fixed at their clean 1%-FPR values. This models measurement jitter or crude evasion, not an adaptive adversary."),
      table(nz, col_w=[3.2 * cm, 3 * cm, 3 * cm, 3 * cm], caption="Table 9. Effect of random relative feature noise (threshold fixed at clean 1% FPR)."),
      P("Detection is stable (about 99.4-99.7%), but the <b>false-alarm rate jumps from about 1% to roughly 47-50%</b> with only 5% noise for both models."),
      P(f"<b>Diagnosis (src/evaluate.py, noise_diagnosis).</b> Perturbing one feature at a time by 5% shows the effect comes from <b>IAT alone</b>: noising only IAT gives {pct(npf_iat['rf'])} (Random Forest) and {pct(npf_iat['xgb'])} (XGBoost) false alarms, "
        f"while noising any single other feature leaves them at or below {pct(npf_other_max, 1)} (baseline about 1%). The reason is in the data: {pct(ben_zero, 1)} of benign test flows have IAT of exactly 0 and {pct(1 - ben_zero, 1)} sit in a single cluster at about 1.665e8 "
        "whose entire range is only 0.006% wide, and no attack flow falls inside that range. The models learned this narrow window as a fingerprint of benign traffic. A 5% perturbation moves those flows about 8 million away from a window roughly 10 thousand wide, "
        "so they are scored as attacks; the false-alarm rate (about 50%) equals the share of benign flows in the cluster. Flows with IAT = 0 are unaffected because multiplicative noise keeps 0 at 0. "
        f"Without IAT, {pct(a_no['noise0.05_fpr'])} false alarms remain at 5% noise; the source of that residual effect was not diagnosed."),
      P("Consequence: this is the shortcut of Section 6.6 seen from the robustness side. A detector keyed on an exact capture-dependent value will fail as soon as the capture setup changes (different sampling or hardware), "
        "here by alerting on half of all benign flows. Before operational use the model should be trained without IAT or with IAT coarsened/noise-augmented, then re-tested."),
      P("6.6 Is IAT a shortcut? Feature ablation", h2)]
ab = abl[["variant", "n_features", "bin_pr_auc_benign", "bin_detect@1%FPR", "bin_test_fpr", "family_macro_f1"]].rename(
    columns={"n_features": "#feat", "bin_pr_auc_benign": "benign PR-AUC", "bin_detect@1%FPR": "detect@1%FPR", "bin_test_fpr": "test FPR", "family_macro_f1": "8-class macro-F1"})
S += [P("IAT has the largest SHAP value. Its values cluster by attack type (about 83 million for most floods, 166 million for several scans/spoofing, 0 for others), which looks like a property of how each attack was captured rather than of attack behaviour. "
        "We retrained XGBoost with the tuned parameters (no re-tuning) with all features, without IAT, and with IAT alone."),
      table(ab, fmt={"#feat": lambda v: str(int(v)), "8-class macro-F1": lambda v: "-" if pd.isna(v) else f"{v:.4f}"}, col_w=[3 * cm, 1.5 * cm, 3 * cm, 2.8 * cm, 2.3 * cm, 3.4 * cm], caption="Table 10. IAT ablation (XGBoost, test)."),
      P(f"IAT alone detects {pct(a_only['bin_detect@1%FPR'])} of attacks at {pct(a_only.bin_test_fpr, 2)} false alarms, one feature carrying almost the whole binary task. Removing it costs little for detection "
        f"(detect@1%FPR {pct(a_all['bin_detect@1%FPR'])} to {pct(a_no['bin_detect@1%FPR'])}) but hurts benign PR-AUC ({a_all.bin_pr_auc_benign:.3f} to {a_no.bin_pr_auc_benign:.3f}) and severely hurts family classification "
        f"(macro-F1 {a_all.family_macro_f1:.3f} to {a_no.family_macro_f1:.3f}; DDoS recall {a_all.recall_DDoS:.3f} to {a_no.recall_DDoS:.3f}, Web {a_all.recall_Web:.2f} to {a_no.recall_Web:.2f}). "
        "We conclude that the reported family-level scores partly depend on a capture-specific feature; cross-dataset testing (e.g. TON_IoT) would be required to know how well they transfer. We could not run it here.")]

# ---------------------------------------------------------------- 7 explainability
S += [P("7. Explainability", h1),
      P("TreeSHAP values were computed for XGBoost on a class-balanced sample of 26,061 validation flows (test untouched). Gain and Random Forest impurity importances give a second view."),
      fig("explain/shap_binary_beeswarm.png", 11.5, "Figure 6. SHAP summary for the binary XGBoost model (right = pushes towards attack)."),
      P(f"The three measures disagree on order but agree on the top group: <b>IAT</b> (mean |SHAP| {imp.loc['IAT','mean_abs_shap']:.2f}), <b>rst_count</b> ({imp.loc['rst_count','mean_abs_shap']:.2f}; {pct(imp.loc['rst_count','xgb_gain'], 0)} of XGBoost gain, {pct(imp.loc['rst_count','rf_impurity'], 0)} of RF impurity) and <b>urg_count</b> ({imp.loc['urg_count','mean_abs_shap']:.2f}). "
        "Security reading: RST and URG flag counts per window capture the abnormal TCP flag mixes produced by RST/FIN, SYN and ACK floods; benign devices show a different flag profile. These are plausible behavioural indicators, whereas IAT is the suspected shortcut (Section 6.6)."),
      fig("explain/shap_family_heatmap.png", 9.6, "Figure 7. Mean |SHAP| of each family's own score on its own flows (IAT excluded, column-normalised)."),
      P("Per family (IAT excluded): Mirai is separated by <i>Protocol Type</i> and <i>Min</i> packet size (some Mirai floods use GRE encapsulation [interpretation]); Recon by <i>Header_Length</i>, <i>Variance</i>, <i>fin_count</i> and <i>syn_count</i> (probe packets with scan-specific flags); "
        "Spoofing by <i>Header_Length</i>; BruteForce by the <i>SSH</i> indicator; Web by <i>flow_duration</i> and <i>Rate</i>. DDoS vs DoS depends mainly on IAT, which explains the large drop without it. "
        "Web and BruteForce have no strongly dominant behavioural feature, consistent with their weak recall. Interpretations are readings of SHAP output, not causal tests.")]

# ---------------------------------------------------------------- 8 deployment
bn = bench.copy()
bn_show = bn[["model", "features", "size_MB", "ms_per_1k_flows", "ms_single_flow", "F1", "PR_AUC_benign", "detect@1%FPR"]].rename(
    columns={"features": "#feat", "size_MB": "size MB", "ms_per_1k_flows": "ms / 1k flows", "ms_single_flow": "ms / flow", "PR_AUC_benign": "benign PR-AUC", "detect@1%FPR": "detect @1%FPR"})
S += [P("8. Deployment perspective: latency, memory and compression", h1),
      P("Latency is the median CPU time (16-core laptop, batch of 1,000 flows or a single flow, 5 and 200 repeats), model size is the uncompressed joblib file. Compressed variants were fixed a priori: fewer trees, or the top-k SHAP features with a 100-tree, depth-8 XGBoost. "
        "Absolute timings are machine-specific and noisy; relative ordering is what matters. Run on a real gateway CPU before relying on them."),
      table(bn_show, fmt={"#feat": lambda v: str(int(v)), "size MB": lambda v: f"{v:.2f}", "ms / 1k flows": lambda v: f"{v:.1f}", "ms / flow": lambda v: f"{v:.2f}", "F1": lambda v: f"{v:.4f}", "benign PR-AUC": lambda v: f"{v:.4f}", "detect @1%FPR": lambda v: f"{v:.4f}"},
            col_w=[5.8 * cm, 1.2 * cm, 1.5 * cm, 1.8 * cm, 1.5 * cm, 1.6 * cm, 1.9 * cm, 1.9 * cm], font=7, caption="Table 11. Deployment benchmark (test set quality, CPU timings)."),
      P(f"Random Forest is the heaviest ({bn.iloc[1].size_MB:.0f} MB, {bn.iloc[1].ms_per_1k_flows:.0f} ms per 1,000 flows). The full boosted models are 8-14x smaller and 5-10x faster. "
        f"A 5-feature, 100-tree XGBoost is {bn.iloc[7].size_MB:.2f} MB and scores 1,000 flows in about {bn.iloc[7].ms_per_1k_flows:.1f} ms while keeping {pct(bn.iloc[7]['detect@1%FPR'])} detection at 1% false alarms, versus {pct(bn.iloc[3]['detect@1%FPR'])} for the full model; "
        f"benign PR-AUC drops from {bn.iloc[3].PR_AUC_benign:.3f} to {bn.iloc[7].PR_AUC_benign:.3f}. For a constrained gateway this is an attractive trade, with the caveat that the top features include IAT. "
        "The single-flow timings (about 1-2 ms for the boosted models) are dominated by library call overhead rather than model size; the 20-tree Random Forest is barely faster than the 100-tree one for the same reason (thread start-up).")]

# ---------------------------------------------------------------- 9 discussion
S += [P("9. Discussion", h1),
      P("<b>Limitations and threats to validity.</b> (1) <i>No time-aware split</i>: flows have no timestamps, so concept drift cannot be simulated and random splitting can still leak near-duplicates beyond exact matches. "
        "(2) <i>Lab data</i>: results reflect one testbed; the IAT finding suggests capture artefacts that would not transfer. (3) <i>Single seed</i>: differences below roughly 0.005 benign PR-AUC between tree models should not be over-interpreted. "
        "(4) <i>Unequal tuning budgets</i> and an unstable LightGBM multiclass search. (5) <i>Small rare classes</i> (Web 594, BruteForce 300 test flows) with wide confidence intervals. "
        "(6) Cleaning removed about 25% of train and about 29% of deduplicated validation/test flows; our test set is therefore a harder, deduplicated version of the provider's, and numbers are not directly comparable with papers that keep duplicates. "
        "(7) Logistic regression did not fully converge for 8 classes."),
      P("<b>Operational considerations.</b> The detector should be recalibrated to the real attack prevalence (Section 6.4), thresholds set from an agreed cost ratio (Section 6.3), the false-alarm sensitivity to small feature shifts must be fixed before any deployment (Section 6.5), "
        "and retraining is needed when devices or capture tooling change. A two-stage design (cheap top-k-feature detector at the gateway, richer family classifier upstream) fits the latency measurements."),
      P("<b>Ethical aspects.</b> Only a publicly released research dataset was used; no attacks were generated and no real system was touched. The data contains no personal information in the features used (no IP addresses or payloads). "
        "False positives can block legitimate devices and false negatives leave compromised devices unnoticed; automated blocking should be avoided without human review. Models trained on lab attacks must not be presented as a complete defence."),
      P("10. Conclusion and future work", h1),
      P(f"A leak-controlled pipeline on CICIoT2023 shows that tree ensembles detect IoT attacks with benign PR-AUC about 0.99 and about 99.5% detection at 1% false alarms, against 0.75 and 97.3% for a linear baseline; XGBoost reaches 8-class macro-F1 {F('XGBoost').macro_f1:.2f}, "
        "and a 5-feature 0.66 MB model keeps nearly all detection power. The security analysis tempers these results: Web, BruteForce and Recon attacks are detected markedly worse, precision collapses at realistic attack prevalence, the models are fragile to small feature noise, "
        "and a suspected capture artefact (IAT) carries much of the signal. Future work: cross-dataset evaluation (TON_IoT, Bot-IoT), time-aware splitting on data with timestamps, noise-augmented or adversarial training, per-feature robustness analysis, "
        "better-tuned LightGBM, and federated learning across gateways.")]

# ---------------------------------------------------------------- refs
S += [PageBreak(), P("References", h1)]
refs = [
    "Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023). CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. <i>Sensors</i>, 23(13), 5941.",
    "Sharafaldin, I., Lashkari, A. H., Ghorbani, A. A. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. <i>ICISSP</i>.",
    "Engelen, G., Rimmer, V., Joosen, W. (2021). Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. <i>IEEE Security and Privacy Workshops</i>.",
    "Arp, D., Quiring, E., Pendlebury, F., et al. (2022). Dos and Don'ts of Machine Learning in Computer Security. <i>USENIX Security Symposium</i>.",
    "Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5-32.",
    "Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. <i>ACM KDD</i>.",
    "Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. <i>NeurIPS</i>.",
    "Lundberg, S. M., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. <i>NeurIPS</i>.",
    "Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. <i>Nature Machine Intelligence</i>, 2(1), 56-67.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <i>JMLR</i>, 12, 2825-2830.",
]
S += [P(f"[{i}] {r}", small) for i, r in enumerate(refs, 1)]
S += [P("AI-usage declaration", h1),
      P("<b>Tool:</b> an AI coding assistant (Claude, run through the omp CLI). <b>Purpose:</b> scaffolding and writing the pipeline code and tests, running the experiments, and drafting the text of this report and the slides. "
        "<b>What was verified:</b> the pipeline stages were re-run (the tuning search itself was not repeated); every stage exited successfully and the preprocessed data was byte-identical on re-run; every number in this report is generated by the scripts in the repository from files in <font face='Courier'>results/</font>; "
        "the figures were inspected visually. Related-work and reference details were written from the assistant's knowledge without live lookup and <b>must be checked against the original papers by the author</b>. "
        "The author remains responsible for the code and conclusions and must be able to explain every part during the defense.")]


def footer(c, d):
    c.saveState()
    c.setStrokeColor(colors.HexColor("#D1D5DB")); c.setLineWidth(0.5)
    c.line(1.8 * cm, 1.4 * cm, A4[0] - 1.8 * cm, 1.4 * cm)
    c.setFillColor(colors.HexColor("#6B7280")); c.setFont("Helvetica", 7.5)
    c.drawString(1.8 * cm, 1 * cm, "IA1 mini-project - CICIoT2023 IoT attack detection")
    c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, f"page {d.page}")
    c.restoreState()


out = ROOT / "deliverables"
out.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(out / "report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                        title="IoT attack detection on CICIoT2023", author=AUTHOR)
# headings get an accent rule; the two key conclusions become call-out boxes
CALLOUTS = ("Consequence: this is the shortcut", "We conclude that the reported family-level")
final = []
for item in S:
    if isinstance(item, Paragraph) and any(item.text.startswith(c) for c in CALLOUTS):
        box = Table([[item]], colWidths=[doc.width])
        box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        final += [Spacer(1, 2), box, Spacer(1, 6)]
        continue
    final.append(item)
    if isinstance(item, Paragraph) and item.style.name == "h1":
        final.append(HRFlowable(width="100%", thickness=0.8, color=ACCENT, spaceBefore=0, spaceAfter=5))
doc.build(final, onFirstPage=footer, onLaterPages=footer)
print("built", out / "report.pdf")
