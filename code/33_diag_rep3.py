"""Why did 3 folds of rep 3 stop after 2/2/14 boosting rounds? Rebuilds the exact fit/ES/cal split of 25_seed_runs.py for those folds and reports:
the ES mlogloss curve, per-ES-well logloss at the best round vs at round 100, the class mix of the ES wells vs the fit wells,
and whether dropping the worst ES well (or re-drawing the ES wells) gives a normal fit. Diagnostic only; nothing here changes the scores."""
import sys
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

F_CAL, F_ES = 0.35, 0.10
EXTRA = dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)
tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, True, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"], "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
sizes = [len(v) for v in folds_block.values()]
widx = {w: np.where(wells == w)[0] for w in uw}
REP = 3
rng0 = np.random.default_rng(100 + REP)
perm = list(rng0.permutation(uw))
cuts = np.cumsum([0] + sizes)
folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}
CASES = [("block", "other", folds_block["other"]), ("randwell", "r4", folds_rand["r4"]), ("randwell", "r5", folds_rand["r5"]), ("block", "q16", folds_block["q16"])]
ix = lambda ws: np.concatenate([widx[w] for w in ws])


def fit(i_fit, i_es, seed, weighted=True):
    cnt = np.bincount(y[i_fit], minlength=N_CLASS).astype(float) + 1
    cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
    cw = cw / cw.min()
    p = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist", device="cuda", max_bin=128, seed=seed, **EXTRA)
    dfit = xgb.DMatrix(X.iloc[i_fit], y[i_fit], weight=cw[y[i_fit]] if weighted else None)
    des = xgb.DMatrix(X.iloc[i_es], y[i_es])
    res = {}
    bst = xgb.train(p, dfit, 1500, evals=[(des, "es")], early_stopping_rounds=60, verbose_eval=False, evals_result=res)
    return bst, np.array(res["es"]["mlogloss"])


for scheme, fold, test_w in CASES:
    rng = np.random.default_rng(1000 * REP + zlib.crc32(fold.encode()) % 997)
    rest = list(rng.permutation([w for w in uw if w not in set(test_w)]))
    n_cal, n_es = int(round(F_CAL * len(rest))), int(round(F_ES * len(rest)))
    cal_w, es_w, fit_w = rest[:n_cal], rest[n_cal:n_cal + n_es], rest[n_cal + n_es:]
    i_fit, i_es = ix(fit_w), ix(es_w)
    print(f"\n##### {scheme} {fold}: nFit {len(fit_w)} nES {len(es_w)} ES rows {len(i_es):,}", flush=True)
    bst, curve = fit(i_fit, i_es, REP)
    print("ES curve (round: loss):", {r: round(float(curve[r]), 3) for r in (0, 1, 2, 5, 10, 20, 50, 100) if r < len(curve)}, "best", int(curve.argmin()) + 1, "rounds run", len(curve))
    pe = {}
    for it_ in (int(curve.argmin()) + 1, 100):
        P = bst.predict(xgb.DMatrix(X.iloc[i_es]), iteration_range=(0, min(it_, bst.num_boosted_rounds())))
        pe[it_] = P
    rows = []
    for w in es_w:
        m = np.isin(i_es, widx[w])
        r = {"well": w, "n": int(m.sum())}
        for it_, P in pe.items():
            r[f"ll@{it_}"] = round(float(log_loss(y[i_es][m], np.clip(P[m], 1e-7, 1), labels=list(range(N_CLASS)))), 3)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    cf = np.bincount(y[i_fit], minlength=N_CLASS) / len(i_fit)
    ce = np.bincount(y[i_es], minlength=N_CLASS) / len(i_es)
    print("class share fit :", np.round(cf, 3))
    print("class share ES  :", np.round(ce, 3))
    print("ES classes absent from fit:", [INV_MAP[k] for k in range(N_CLASS) if ce[k] > 0 and cf[k] == 0])
    # redraw: swap ES wells for 10 other fit wells, same seed
    rng2 = np.random.default_rng(7)
    sw = list(rng2.permutation(fit_w))
    es2, fit2 = sw[:n_es], sw[n_es:] + es_w
    bst2, curve2 = fit(ix(fit2), ix(es2), REP)
    print("re-drawn ES wells: best round", int(curve2.argmin()) + 1, "ES loss", round(float(curve2.min()), 3))
    bst3, curve3 = fit(i_fit, i_es, REP, weighted=False)
    print("unweighted training, same ES: best round", int(curve3.argmin()) + 1, "ES loss", round(float(curve3.min()), 3))
    bst4, curve4 = fit(i_fit, i_es, REP + 50)
    print("same split, other xgb seed:   best round", int(curve4.argmin()) + 1, "ES loss", round(float(curve4.min()), 3))
print("done", flush=True)
