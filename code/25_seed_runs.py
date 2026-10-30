"""Repeats 06b_block_save.py for extra repetitions (default 2-4) into results/scores_seeds. Same block folds;
each repetition draws new random-well folds, new fit/ES/calibration well splits and a new XGBoost seed (seed = rep)."""
import json
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda"
REP_LIST = range(int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else range(2, 5)
F_CAL, F_ES = 0.35, 0.10
EXTRA = dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5,
             min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)
OUT = RES + r"\scores_seeds"
os.makedirs(OUT, exist_ok=True)

tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, True, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
wid = {w: i for i, w in enumerate(uw)}
json.dump(uw, open(OUT + r"\wells_list.json", "w"))
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"],
          "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
widx = {w: np.where(wells == w)[0] for w in uw}
sizes = [len(v) for v in folds_block.values()]
wid_arr = np.array([wid[w] for w in wells], dtype=np.int16)

t0 = time.time()
for rep in REP_LIST:
    rng0 = np.random.default_rng(100 + rep)
    perm = list(rng0.permutation(uw))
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
            ix = lambda ws: np.concatenate([widx[w] for w in ws])
            i_fit, i_es, i_cal, i_te = ix(fit_w), ix(es_w), ix(cal_w), ix(test_w)
            cnt = np.bincount(y[i_fit], minlength=N_CLASS).astype(float) + 1
            cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
            cw = cw / cw.min()
            p = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist",
                     device=DEV, max_bin=128, seed=rep, **EXTRA)
            dfit = xgb.DMatrix(X.iloc[i_fit], y[i_fit], weight=cw[y[i_fit]])
            des = xgb.DMatrix(X.iloc[i_es], y[i_es])
            bst = xgb.train(p, dfit, num_boost_round=1500, evals=[(des, "es")], early_stopping_rounds=60, verbose_eval=False)
            it = (0, bst.best_iteration + 1)
            pc = bst.predict(xgb.DMatrix(X.iloc[i_cal]), iteration_range=it)
            pt = bst.predict(xgb.DMatrix(X.iloc[i_te]), iteration_range=it)
            np.savez_compressed(fn, p_cal=pc.astype(np.float16), y_cal=y[i_cal].astype(np.int8), w_cal=wid_arr[i_cal],
                                p_te=pt.astype(np.float16), y_te=y[i_te].astype(np.int8), w_te=wid_arr[i_te],
                                n_fit_wells=len(fit_w), n_cal_wells=len(cal_w), iters=bst.best_iteration + 1)
            print(f"rep{rep} {scheme:8s} {fold:6s} nTest={len(test_w):2d} nFit={len(fit_w)} nCal={len(cal_w)} "
                  f"pen={penalty_score(y[i_te], pt.argmax(1), A):.3f} iters={bst.best_iteration + 1} t={time.time() - t0:.0f}s", flush=True)
print("saved", flush=True)
