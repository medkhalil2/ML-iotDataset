# MY NOTES - demo.py
# The live demo for the defense. It loads the models I already froze (nothing is retrained here)
# and scores a few random test flows, so the audience sees an ALERT / ok verdict plus the predicted attack family.
# SAY: "two models cooperate: a detector (attack or not) and a family classifier (which kind of attack)".
# SAY: "scoring a batch takes a few milliseconds, which is why this could run on a gateway".
"""Small demo: score some flows with the saved models (random forest detector, XGBoost family classifier).
Usage: python src/demo.py [--n 12] [--seed 1] [--csv path]
Without --csv it samples flows from the processed test split."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.data import LABEL_COL, MODELS, PROC, RESULTS
from src.data import FAMILIES

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--csv", type=str, default=None, help="raw CICIoT2023-format CSV (46 feature columns)")
a = ap.parse_args()

# The model choice comes from chosen.json (decided on validation data), not from me picking my favourite after seeing test results.
plan = joblib.load(PROC / "prep.joblib")["plan"]
chosen = json.loads((RESULTS / "chosen.json").read_text())
det = joblib.load(MODELS / f"{chosen['binary']['model']}_binary.joblib")
fam = joblib.load(MODELS / f"{chosen['family']['model']}_family.joblib")
# XGBoost was trained on my GPU; the demo runs on CPU so it works on any laptop (including the jury's).
if hasattr(fam, "set_params") and chosen["family"]["model"] == "xgb":
    fam.set_params(device="cpu")
# 0.5 = default decision threshold. In the report I also show other thresholds (fixed 1% false-alarm rate, cost-based).
THRESH = 0.5

df = pd.read_csv(a.csv) if a.csv else pd.read_parquet(PROC / "test.parquet")
df = df.sample(min(a.n, len(df)), random_state=a.seed)
# Same columns the models were trained on (plan.kept = after dropping constant and duplicated features).
X = df[plan.kept].astype("float32")
t = time.perf_counter()
p_attack = det.predict_proba(X)[:, 1]
fam_pred = fam.predict_proba(X).argmax(1)
ms = (time.perf_counter() - t) * 1000
out = pd.DataFrame({"true_label": df[LABEL_COL].to_numpy() if LABEL_COL in df else "?", "P(attack)": p_attack.round(3),
                    "verdict": ["ALERT" if p > THRESH else "ok" for p in p_attack], "predicted_family": [FAMILIES[i] for i in fam_pred]})
print(out.to_string(index=False))
print(f"\nscored {len(df)} flows in {ms:.1f} ms (detector: {chosen['binary']['model']}, family model: {chosen['family']['model']}, threshold {THRESH})")
