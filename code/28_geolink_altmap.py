"""Sensitivity of the GeoLink class-wise conclusions to the class mapping.
Coarser mappings are obtained by summing the saved 16-class probabilities (no refit); a finer mapping (code-level) needs a refit, see 29_.
arg1 = 'fine' analyses results/scores_geolink_fine (20 classes at code level, written by 29_) with the identity mapping."""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

MIN_N, ALPHAS = 20, (0.1,)
D = RES + r"\scores_geolink"
NAMES = json.load(open(D + r"\meta.json"))["names"]
MAPS = {
    "M0_16": {n: n for n in NAMES},
    "M2_medium9": {"Sand": "Sandstone", "CrossBeddedSand": "Sandstone", "ShalySandstone": "SandMixed", "CalcSandstone": "SandMixed",
                   "Silt": "Fines", "Shale": "Fines", "Chalk": "Chalk", "Limestone": "Carbonate", "SandyLimestone": "Carbonate",
                   "Dolomite": "Carbonate", "Halite": "Evaporite", "Anhydrite": "Evaporite", "Gypsum": "Evaporite", "Coal": "Coal",
                   "Extrusive": "Extrusive", "Conglomerate": "Conglomerate"},
    "M1_coarse6": {"Sand": "Sandy", "CrossBeddedSand": "Sandy", "ShalySandstone": "Sandy", "CalcSandstone": "Sandy", "Conglomerate": "Sandy",
                   "Silt": "Fines", "Shale": "Fines", "Chalk": "Carbonate", "Limestone": "Carbonate", "SandyLimestone": "Carbonate",
                   "Dolomite": "Carbonate", "Halite": "Evaporite", "Anhydrite": "Evaporite", "Gypsum": "Evaporite", "Coal": "Coal",
                   "Extrusive": "Extrusive"},
}
FINE = len(sys.argv) > 1 and sys.argv[1] == "fine"
if FINE:
    D = RES + r"\scores_geolink_fine"
    NAMES = json.load(open(D + r"\meta.json"))["names"]
    MAPS = {"M3_fine20": {n: n for n in NAMES}}
TAG = "_fine" if FINE else ""
pd.set_option("display.width", 230)
files = sorted(glob.glob(D + r"\*_*_*.npz"))


def cq(s, a):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n), method="higher")


def crc_units(units, a):
    m = len(units)
    if m == 0 or a * (m + 1) <= 1:
        return np.inf
    allv = np.concatenate(units)
    grid = np.unique(np.quantile(allv, np.linspace(0, 1, 801)))
    R = np.mean([1.0 - np.searchsorted(np.sort(s), grid, side="right") / len(s) for s in units], axis=0)
    ok = np.where((m / (m + 1)) * R + 1.0 / (m + 1) <= a)[0]
    return grid[ok[0]] if len(ok) else np.inf


C, W, MK, OV = [], [], [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc0, yc0, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt0, yt0, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    for mname, mp_ in MAPS.items():
        new = sorted(set(mp_.values()), key=list(mp_.values()).index)
        L = np.array([new.index(mp_[n]) for n in NAMES])
        K = len(new)
        M = np.zeros((len(NAMES), K), np.float32)
        M[np.arange(len(NAMES)), L] = 1
        pc, pt, yc, yt = pc0 @ M, pt0 @ M, L[yc0], L[yt0]
        sc = 1 - pc[np.arange(len(yc)), yc]
        Pte = 1 - pt
        units_all = [sc[wc == w] for w in cal_wells]
        units_k = {k: [sc[(wc == w) & (yc == k)] for w in cal_wells if ((wc == w) & (yc == k)).sum() >= MIN_N] for k in range(K)}
        for k in range(K):
            MK.append((mname, scheme, rep, fold, new[k], len(units_k[k])))
        for a in ALPHAS:
            q_pool, q_crc = cq(sc, a), crc_units(units_all, a)
            mp, mf = np.full(K, q_pool), np.full(K, q_crc)
            for k in range(K):
                sk = sc[yc == k]
                if len(sk) >= 30:
                    mp[k] = cq(sk, a)
                qk = crc_units(units_k[k], a)
                if np.isfinite(qk):
                    mf[k] = qk
            for meth, thr in (("lac_pooled", np.full(K, q_pool)), ("crc_well", np.full(K, q_crc)), ("mond_pooled", mp), ("mond_crc_fb", mf)):
                S = Pte <= thr[None, :]
                cov = S[np.arange(len(yt)), yt]
                size = S.sum(1)
                pw = []
                for w in test_wells:
                    mk_ = wt == w
                    pw.append(cov[mk_].mean())
                    W.append((mname, scheme, rep, fold, a, meth, int(w), cov[mk_].mean(), size[mk_].mean()))
                    for k in range(K):
                        m = mk_ & (yt == k)
                        if m.sum() >= MIN_N:
                            C.append((mname, scheme, rep, fold, a, meth, int(w), new[k], cov[m].mean()))
    if (fi + 1) % 16 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

Wd = pd.DataFrame(W, columns=["map", "scheme", "rep", "fold", "alpha", "method", "well", "cov", "size"])
Cd = pd.DataFrame(C, columns=["map", "scheme", "rep", "fold", "alpha", "method", "well", "cls", "cov"])
Mk = pd.DataFrame(MK, columns=["map", "scheme", "rep", "fold", "cls", "m_k"])
Wd.to_csv(RES + rf"\geolink_altmap{TAG}_wells.csv", index=False)
Cd.to_csv(RES + rf"\geolink_altmap{TAG}_classes.csv", index=False)
METH = ["lac_pooled", "crc_well", "mond_pooled", "mond_crc_fb"]
print("\n=== overall well-averaged coverage and mean set size, alpha=0.1 ===")
print(Wd.groupby(["map", "scheme", "method"])[["cov", "size"]].mean().unstack("method").round(3).to_string())
for mname in MAPS:
    sub = Cd[(Cd["map"] == mname) & (Cd.scheme == "block")]
    tab = sub.groupby(["cls", "method"])["cov"].mean().unstack("method")[METH]
    tab["pairs"] = sub[sub.method == "lac_pooled"].groupby("cls").size()
    tab = tab.join(Mk[(Mk["map"] == mname) & (Mk.scheme == "block")].groupby("cls")["m_k"].mean().rename("m_k"))
    low = sub.assign(low=lambda d: d["cov"] < 0.8).groupby(["cls", "method"])["low"].mean().unstack("method")["mond_crc_fb"].rename("lt80_mond_crc_fb")
    print(f"\n=== {mname} (block, alpha=0.1): class coverage over (test well, class) pairs ===")
    print(tab.join(low).sort_values("pairs", ascending=False).round(3).to_string())
