"""Refit the 3 degenerate folds of rep 3 (see 33_diag_rep3.py: ES wells hold classes with ~0 fit support, ES mlogloss explodes, stop at round 2/14).
Same test and calibration wells as 25_seed_runs.py; only the fit/ES wells are re-split (seeded redraws among the non-test, non-calibration wells)
until the ES fit is sane (best round >= 40 and ES loss < 2). The accept rule uses ES wells only, never test or calibration data.
Outputs to results/scores_seeds_fix (same file names), originals untouched. 26_seed_analysis.py 'fix' replaces the 3 files."""
import os
import sys
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

F_CAL, F_ES, REP = 0.35, 0.10, 3
EXTRA = dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)
OUT = RES + r"\scores_seeds_fix2"
os.makedirs(OUT, exist_ok=True)
tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, True, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
wid = {w: i for i, w in enumerate(uw)}
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"], "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
sizes = [len(v) for v in folds_block.values()]
widx = {w: np.where(wells == w)[0] for w in uw}
wid_arr = np.array([wid[w] for w in wells], dtype=np.int16)
perm = list(np.random.default_rng(100 + REP).permutation(uw))
cuts = np.cumsum([0] + sizes)
folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}
TARGET = [("randwell", "r5", folds_rand["r5"])]
ix = lambda ws: np.concatenate([widx[w] for w in ws])
for scheme, fold, test_w in TARGET:
    rng = np.random.default_rng(1000 * REP + zlib.crc32(fold.encode()) % 997)
    rest = list(rng.permutation([w for w in uw if w not in set(test_w)]))
    n_cal, n_es = int(round(F_CAL * len(rest))), int(round(F_ES * len(rest)))
    cal_w, pool = rest[:n_cal], rest[n_cal:]
    i_cal, i_te = ix(cal_w), ix(test_w)
    for attempt in range(40):
        rr = np.random.default_rng(7000 + attempt)
        sw = list(rr.permutation(pool))
        es_w, fit_w = sw[:n_es], sw[n_es:]
        i_fit, i_es = ix(fit_w), ix(es_w)
        sup = np.bincount(y[i_fit], minlength=N_CLASS) >= 500   # ES loss only on classes with >= 500 fit rows (ES wells + fit rows only)
        i_es = i_es[sup[y[i_es]]]
        cnt = np.bincount(y[i_fit], minlength=N_CLASS).astype(float) + 1
        cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
        cw = cw / cw.min()
        p = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist", device="cuda", max_bin=128, seed=REP, **EXTRA)
        res = {}
        bst = xgb.train(p, xgb.DMatrix(X.iloc[i_fit], y[i_fit], weight=cw[y[i_fit]]), 1500, evals=[(xgb.DMatrix(X.iloc[i_es], y[i_es]), "es")],
                        early_stopping_rounds=60, verbose_eval=False, evals_result=res)
        best, loss = bst.best_iteration + 1, min(res["es"]["mlogloss"])
        print(f"[ES restricted to supported classes] {scheme} {fold} attempt {attempt}: best round {best} ES loss {loss:.3f}", flush=True)
        if best >= 40 and loss < 2:
            break
    else:
        print("NO sane fit found for", scheme, fold, flush=True)
        continue
    it = (0, best)
    pc, pt = bst.predict(xgb.DMatrix(X.iloc[i_cal]), iteration_range=it), bst.predict(xgb.DMatrix(X.iloc[i_te]), iteration_range=it)
    np.savez_compressed(OUT + rf"\{scheme}_{REP}_{fold}.npz", p_cal=pc.astype(np.float16), y_cal=y[i_cal].astype(np.int8), w_cal=wid_arr[i_cal],
                        p_te=pt.astype(np.float16), y_te=y[i_te].astype(np.int8), w_te=wid_arr[i_te], n_fit_wells=len(fit_w), n_cal_wells=len(cal_w), iters=best)
    print(f"saved {scheme} {fold}: pen={penalty_score(y[i_te], pt.argmax(1), A):.3f} attempts={attempt + 1}", flush=True)
print("done", flush=True)
