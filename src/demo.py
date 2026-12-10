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

plan = joblib.load(PROC / "prep.joblib")["plan"]
chosen = json.loads((RESULTS / "chosen.json").read_text())
det = joblib.load(MODELS / f"{chosen['binary']['model']}_binary.joblib")
fam = joblib.load(MODELS / f"{chosen['family']['model']}_family.joblib")
if hasattr(fam, "set_params") and chosen["family"]["model"] == "xgb":
    fam.set_params(device="cpu")
THRESH = 0.5

df = pd.read_csv(a.csv) if a.csv else pd.read_parquet(PROC / "test.parquet")
df = df.sample(min(a.n, len(df)), random_state=a.seed)
X = df[plan.kept].astype("float32")
t = time.perf_counter()
p_attack = det.predict_proba(X)[:, 1]
fam_pred = fam.predict_proba(X).argmax(1)
ms = (time.perf_counter() - t) * 1000
out = pd.DataFrame({"true_label": df[LABEL_COL].to_numpy() if LABEL_COL in df else "?", "P(attack)": p_attack.round(3),
                    "verdict": ["ALERT" if p > THRESH else "ok" for p in p_attack], "predicted_family": [FAMILIES[i] for i in fam_pred]})
print(out.to_string(index=False))
print(f"\nscored {len(df)} flows in {ms:.1f} ms (detector: {chosen['binary']['model']}, family model: {chosen['family']['model']}, threshold {THRESH})")
