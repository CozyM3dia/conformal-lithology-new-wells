"""Baseline variants. Selection rule: choose by val (10 held-out train wells) + open test.
Hidden test is reported for every variant but NOT used to choose."""
import sys
import time
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda"
tr, lb, hd, A = load_all()
cm = fit_cat_maps(tr)
feats = {}
for wn in (False, True):
    t0 = time.time()
    d_tr, X_tr = build_features(tr, cm, True, wn)
    d_lb, X_lb = build_features(lb, cm, True, wn)
    d_hd, X_hd = build_features(hd, cm, True, wn)
    feats[wn] = (d_tr, X_tr, d_lb, X_lb, d_hd, X_hd)
    print(f"features wellnorm={wn}: {X_tr.shape[1]} cols, {time.time() - t0:.0f}s", flush=True)

d_tr = feats[False][0]
ytr, ylb, yhd = encode_labels(d_tr), encode_labels(feats[False][2]), encode_labels(feats[False][4])
gss = GroupShuffleSplit(n_splits=1, test_size=10, random_state=0)
i_fit, i_val = next(gss.split(d_tr, ytr, groups=d_tr["WELL"]))
np.save(RES + r"\split_val_idx.npy", i_val)

cnt = np.bincount(ytr[i_fit], minlength=N_CLASS).astype(float) + 1
cw = (cnt.sum() / (N_CLASS * cnt)) ** 0.5
cw = np.clip(cw / cw.min(), 1, 20)
print("class weights:", np.round(cw, 2).tolist(), flush=True)

BASE = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist",
            device=DEV, max_bin=128, random_state=0)
CFG = {
    "V0_ctx": (False, False, dict(max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)),
    "V1_wellnorm": (True, False, dict(max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)),
    "V2_wn_cw": (True, True, dict(max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)),
    "V3_wn_cw_reg": (True, True, dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5,
                                      min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)),
}


def fit_predict(wn, use_cw, extra, seed=0):
    d_tr, X_tr, d_lb, X_lb, d_hd, X_hd = feats[wn]
    p = dict(BASE, **extra, seed=seed)
    w = cw[ytr[i_fit]] if use_cw else None
    dfit = xgb.DMatrix(X_tr.iloc[i_fit], ytr[i_fit], weight=w)
    dval = xgb.DMatrix(X_tr.iloc[i_val], ytr[i_val])
    bst = xgb.train(p, dfit, num_boost_round=1500, evals=[(dval, "val")], early_stopping_rounds=60, verbose_eval=False)
    it = (0, bst.best_iteration + 1)
    out = {k: bst.predict(xgb.DMatrix(X), iteration_range=it)
           for k, X in [("val", X_tr.iloc[i_val]), ("open", X_lb), ("hidden", X_hd)]}
    return out, bst.best_iteration


Y = {"val": ytr[i_val], "open": ylb, "hidden": yhd}


def report(name, P, extra=""):
    row = [name]
    for k in ("val", "open", "hidden"):
        pred = P[k].argmax(1)
        row.append(f"{k}={penalty_score(Y[k], pred, A):.4f}/F1m={f1_score(Y[k], pred, average='macro'):.3f}")
    print(" | ".join(row), extra, flush=True)


results = {}
for name, (wn, ucw, extra) in CFG.items():
    t0 = time.time()
    P, it = fit_predict(wn, ucw, extra)
    results[name] = P
    report(name, P, f"iters={it + 1} t={time.time() - t0:.0f}s")

# ensemble: 3 seeds of the regularised config
Ps = []
for s in (1, 2, 3):
    P, it = fit_predict(True, True, CFG["V3_wn_cw_reg"][2], seed=s)
    Ps.append(P)
    print(f"  seed {s} iters={it + 1}", flush=True)
Pens = {k: np.mean([P[k] for P in Ps] + [results["V3_wn_cw_reg"][k]], axis=0) for k in Y}
results["V4_ens4"] = Pens
report("V4_ens4(V3 x4 seeds)", Pens)

# penalty-aware decision on the ensemble
for k in Y:
    pass
row = ["V4_ens4+bayes"]
for k in Y:
    pred = (Pens[k] @ A).argmin(1)
    row.append(f"{k}={penalty_score(Y[k], pred, A):.4f}/F1m={f1_score(Y[k], pred, average='macro'):.3f}")
print(" | ".join(row), flush=True)

np.savez_compressed(RES + r"\strong_probs.npz", **{f"{n}_{k}": v for n, P in results.items() for k, v in P.items()},
                    y_val=Y["val"], y_open=Y["open"], y_hidden=Y["hidden"],
                    well_val=d_tr["WELL"].values[i_val], well_open=feats[False][2]["WELL"].values,
                    well_hidden=feats[False][4]["WELL"].values)
print("saved", flush=True)
