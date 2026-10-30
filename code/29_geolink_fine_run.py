"""Finer class mapping for GeoLink (sensitivity of 28_geolink_altmap.py): 20 classes at code level (codes 2, 6, 12, 13 no longer merged); 1 repetition by default.
Base protocol as 21_geolink_run.py / 06b_block_save.py.
220 labelled wells, 16 classes (GeoLink codes merged by 'Lithology Attribute' of the provided xlsx), leave-quadrant-out vs random-well folds,
fit/early-stop/calibration/test wells disjoint, XGBoost (class-weighted, regularised). Calibration/test rows: every 3rd labelled row."""
import json
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import DATA, RES

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
F_CAL, F_ES, S_EV = 0.35, 0.10, 3
OUT = RES + r"\scores_geolink_fine"
os.makedirs(OUT, exist_ok=True)
EXTRA = dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50,
             reg_lambda=10, reg_alpha=1, gamma=0.5)

CLASSES = {"Sand": (1,), "SiltySand": (2,), "CrossBeddedSand": (3,), "ShalySandstone": (4,), "Silt": (5,), "ShalySilt": (6,), "Shale": (7,),
           "Chalk": (9,), "CalcSandstone": (10,), "Limestone": (11,), "ArgillLimestone": (12,), "Marlstone": (13,), "Dolomite": (15,),
           "SandyLimestone": (16,), "Conglomerate": (17,), "Coal": (18,), "Extrusive": (19,), "Halite": (21, 32, 33, 34), "Anhydrite": (22,),
           "Gypsum": (26,)}
NAMES = list(CLASSES)
K = len(NAMES)
code2id = {c: i for i, (_, cs) in enumerate(CLASSES.items()) for c in cs}
LOGS = ["GR", "RDEP", "RHOB", "RMED", "DTC", "CALI", "NPHI", "DRHO", "RSHA", "SP", "BS", "PEF"]
RESIST = ["RDEP", "RMED", "RSHA"]
CTX = ["GR", "RHOB", "NPHI", "DTC", "RDEP"]

G = pd.read_parquet(DATA + r"\geolink.parquet")
G = G.sort_values(["WELL", "DEPT"], kind="stable").reset_index(drop=True)
for c in LOGS:
    if c not in G:
        G[c] = np.nan
X = pd.DataFrame(index=G.index)
for c in LOGS:
    v = G[c].astype("float32")
    if c in RESIST:
        v = np.log10(v.clip(lower=1e-3))
    X[c] = v
grp = X[LOGS].groupby(G["WELL"], sort=False)
med, q25, q75 = grp.quantile(0.5), grp.quantile(0.25), grp.quantile(0.75)
wv = G["WELL"].values
for c in LOGS:
    scale = ((q75[c] - q25[c]) / 1.349).reindex(wv).values
    X[f"{c}_wz"] = ((X[c].values - med[c].reindex(wv).values) / (scale + 1e-3)).astype("float32")
X["DEPT"] = G["DEPT"].astype("float32")
g2 = X[CTX].groupby(G["WELL"], sort=False)
for w in (15, 61):
    roll = g2.rolling(w, center=True, min_periods=3)
    m = roll.mean().reset_index(level=0, drop=True).sort_index()
    s = roll.std().reset_index(level=0, drop=True).sort_index()
    for c in CTX:
        X[f"{c}_m{w}"] = m[c].astype("float32")
        X[f"{c}_s{w}"] = s[c].astype("float32")
        X[f"{c}_d{w}"] = (X[c] - m[c]).astype("float32")
for c in CTX:
    X[f"{c}_grad"] = g2[c].diff().astype("float32")
lab = G["LITHOLOGY_GEOLINK"].round().map(code2id)
keep = lab.notna().values
X, G, y = X[keep].reset_index(drop=True), G[keep].reset_index(drop=True), lab[keep].astype(int).values
wells = G["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
print(f"labelled rows {len(y):,}; wells {len(uw)}; features {X.shape[1]}; classes {K}", flush=True)
cnt = np.bincount(y, minlength=K)
print("class rows:", dict(zip(NAMES, cnt.tolist())), flush=True)
json.dump(dict(wells=uw, names=NAMES), open(OUT + r"\meta.json", "w"))
widx = {w: np.where(wells == w)[0] for w in uw}
wid_arr = np.array([uw.index(w) for w in wells], dtype=np.int16) if False else pd.Series(wells).map({w: i for i, w in enumerate(uw)}).values.astype(np.int16)
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q15": ["15"], "q16": ["16"], "q25": ["25"], "q30": ["30"], "q31": ["31"], "q34": ["34"], "q35": ["35"],
          "other": ["6", "7", "17", "24", "26", "29", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
print("block fold sizes:", {g: len(v) for g, v in folds_block.items()}, flush=True)
sizes = [len(v) for v in folds_block.values()]
Xv = X.values.astype(np.float32)

t0 = time.time()
for rep in range(REPS):
    perm = list(np.random.default_rng(100 + rep).permutation(uw))
    cuts = np.cumsum([0] + sizes)
    folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}
    for scheme, folds in (("block", folds_block), ("randwell", folds_rand)):
        for fold, test_w in folds.items():
            fn = OUT + rf"\{scheme}_{rep}_{fold}.npz"
            if os.path.exists(fn):
                continue
            rng = np.random.default_rng(1000 * rep + zlib.crc32(fold.encode()) % 997)
            rest = list(rng.permutation([w for w in uw if w not in set(test_w)]))
            n_cal, n_es = int(round(F_CAL * len(rest))), int(round(F_ES * len(rest)))
            cal_w, es_w, fit_w = rest[:n_cal], rest[n_cal:n_cal + n_es], rest[n_cal + n_es:]
            ix = lambda ws, s=1: np.concatenate([widx[w][::s] for w in ws])
            i_fit, i_es, i_cal, i_te = ix(fit_w), ix(es_w, S_EV), ix(cal_w, S_EV), ix(test_w, S_EV)
            c = np.bincount(y[i_fit], minlength=K).astype(float) + 1
            cw = np.clip((c.sum() / (K * c)) ** 0.5, 1, None)
            cw /= cw.min()
            p = dict(objective="multi:softprob", num_class=K, eval_metric="mlogloss", tree_method="hist", device=DEV, max_bin=128, seed=rep, **EXTRA)
            bst = xgb.train(p, xgb.DMatrix(Xv[i_fit], y[i_fit], weight=cw[y[i_fit]]), 1500,
                            evals=[(xgb.DMatrix(Xv[i_es], y[i_es]), "es")], early_stopping_rounds=60, verbose_eval=False)
            it = (0, bst.best_iteration + 1)
            pc = bst.predict(xgb.DMatrix(Xv[i_cal]), iteration_range=it)
            pt = bst.predict(xgb.DMatrix(Xv[i_te]), iteration_range=it)
            np.savez_compressed(fn, p_cal=pc.astype(np.float16), y_cal=y[i_cal].astype(np.int8), w_cal=wid_arr[i_cal],
                                p_te=pt.astype(np.float16), y_te=y[i_te].astype(np.int8), w_te=wid_arr[i_te],
                                n_fit_wells=len(fit_w), n_cal_wells=len(cal_w), iters=bst.best_iteration + 1)
            acc = float((pt.argmax(1) == y[i_te]).mean())
            print(f"rep{rep} {scheme:8s} {fold:6s} nTest={len(test_w):3d} nFit={len(fit_w)} nCal={len(cal_w)} acc={acc:.3f} iters={bst.best_iteration + 1} t={time.time() - t0:.0f}s", flush=True)
print("saved", flush=True)
