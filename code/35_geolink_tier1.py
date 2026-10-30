"""Tier-1 escalation rule on GeoLink (16 classes, saved scores, no refit). Tier-1 = Halite + Anhydrite (Basement does not exist in GeoLink).
No penalty matrix exists for GeoLink, so only the probability rule s = P(Halite)+P(Anhydrite) >= tau is tested: fixed-tau sweep vs random review,
and tau calibrated on the calibration wells' tier-1 samples (delta = 0.05/0.1/0.2 quantile). m_t1 = calibration wells with >= 20 tier-1 samples."""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

D = RES + r"\scores_geolink"
NAMES = json.load(open(D + r"\meta.json"))["names"]
T1 = [NAMES.index("Halite"), NAMES.index("Anhydrite")]
TAUS = (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)
rows, cal_rows = [], []
for f in sorted(glob.glob(D + r"\*_*_*.npz")):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt = z["p_te"].astype(np.float32), z["y_te"].astype(int)
    sc, st = pc[:, T1].sum(1), pt[:, T1].sum(1)
    t1c, t1t = np.isin(yc, T1), np.isin(yt, T1)
    m_t1 = sum(1 for w in np.unique(wc) if (t1c & (wc == w)).sum() >= 20)
    if t1t.sum() == 0:
        continue
    taus = {f"fixed{t}": t for t in TAUS}
    if t1c.sum() >= 10:
        for d in (0.05, 0.1, 0.2):
            taus[f"cal{d}"] = float(np.quantile(sc[t1c], d))
    for name, tau in taus.items():
        esc = st >= tau
        rows.append(dict(scheme=scheme, rep=rep, fold=fold, rule=name, tau=tau, n_t1=int(t1t.sum()), miss=1 - esc[t1t].mean(), review=esc.mean(), m_t1=m_t1))
R = pd.DataFrame(rows)
R.to_csv(RES + r"\geolink_tier1_rows.csv", index=False)
pd.set_option("display.width", 200)
print("folds with tier-1 test samples:", R.groupby(["scheme", "rep", "fold"]).ngroups, "| median m_t1:", R.drop_duplicates(["scheme", "rep", "fold"]).m_t1.median(),
      "| max m_t1:", R.m_t1.max())
g = R.groupby(["scheme", "rule"]).agg(miss=("miss", "mean"), miss_max=("miss", "max"), review=("review", "mean"), folds=("miss", "size")).round(3)
g["random_miss_at_same_review"] = (1 - g["review"]).round(3)
print(g.to_string())
