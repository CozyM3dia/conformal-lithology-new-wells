"""Stronger FORCE 2020 baseline on the official split. Selection uses val (10 held-out train wells) + open test only; hidden is reported, never used to choose.
Feature set v2 = v1 (88 cols: logs, per-well z, rolling stats) + multi-scale context, lags/leads, depth-in-formation, and leave-one-well-out formation/group class priors."""
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

KEY = ["GR", "RHOB", "NPHI", "DTC", "RDEP", "PEF"]


def build_v2(df, cm):
    df, X = build_features(df, cm, True, True)
    w = df["WELL"]
    gw = X[[c + "_wz" for c in KEY]].groupby(w, sort=False)
    new = {}
    for s in (5, 20, 60):
        for sign in (1, -1):
            sh = gw.shift(sign * s)
            for c in KEY:
                new[f"{c}_wz_sh{sign * s}"] = sh[c + "_wz"].astype("float32")
    roll = gw.rolling(201, center=True, min_periods=10)
    m = roll.mean().reset_index(level=0, drop=True).sort_index()
    sd = roll.std().reset_index(level=0, drop=True).sort_index()
    for c in KEY:
        new[f"{c}_wz_m201"] = m[c + "_wz"].astype("float32")
        new[f"{c}_wz_s201"] = sd[c + "_wz"].astype("float32")
    for lvl in ("FORMATION", "GROUP"):
        g = df.groupby(["WELL", lvl], sort=False)["DEPTH_MD"]
        mn, mx = g.transform("min"), g.transform("max")
        new[f"{lvl}_depth_in"] = (df["DEPTH_MD"] - mn).astype("float32")
        new[f"{lvl}_thick"] = (mx - mn).astype("float32")
        new[f"{lvl}_frac"] = ((df["DEPTH_MD"] - mn) / (mx - mn + 1e-3)).astype("float32")
    X = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
    return df, X


t0 = time.time()
tr, lb, hd, A = load_all()
cm = fit_cat_maps(tr)
d_tr, X_tr = build_v2(tr, cm)
d_lb, X_lb = build_v2(lb, cm)
d_hd, X_hd = build_v2(hd, cm)
ytr, ylb, yhd = encode_labels(d_tr), encode_labels(d_lb), encode_labels(d_hd)
print(f"features v2: {X_tr.shape[1]} cols ({time.time() - t0:.0f}s)", flush=True)

gss = GroupShuffleSplit(n_splits=1, test_size=10, random_state=0)
i_fit, i_val = next(gss.split(X_tr, ytr, groups=d_tr["WELL"]))
np.save(RES + r"\split_val_idx_v2.npy", i_val)

# ---- formation / group priors; LOWO for rows used to fit, plain training-well priors for val/open/hidden ----
K = N_CLASS
for lvl in ("FORMATION", "GROUP"):
    col = X_tr[lvl].values.astype(int)
    wells_tr = d_tr["WELL"].values
    fit_mask = np.zeros(len(ytr), bool); fit_mask[i_fit] = True
    T = np.zeros((int(col.max()) + 2, K))
    np.add.at(T, (col[fit_mask] + 1, ytr[fit_mask]), 1)
    glob = np.bincount(ytr[fit_mask], minlength=K) / fit_mask.sum()
    a = 5.0
    # per (well, code) counts for LOWO on fit rows
    kd = pd.DataFrame({"w": wells_tr, "c": col})
    groups = kd.groupby(["w", "c"]).indices
    P = np.zeros((len(ytr), K), np.float32)
    for (w_, c_), rows in groups.items():
        t = T[c_ + 1].copy()
        fr = rows[fit_mask[rows]]
        if len(fr):
            t = t - np.bincount(ytr[fr], minlength=K)
        P[rows] = (t + a * glob) / (t.sum() + a)
    # for held-out rows (val, and rows of wells not in fit) use the full fit-well tables
    for mask_name, rows in (("val", i_val),):
        t = T[col[rows] + 1]
        P[rows] = ((t + a * glob) / (t.sum(1, keepdims=True) + a)).astype(np.float32)
    def apply(df_, X_):
        c = X_[lvl].values.astype(int)
        t = T[np.clip(c + 1, 0, T.shape[0] - 1)]
        return ((t + a * glob) / (t.sum(1, keepdims=True) + a)).astype(np.float32)
    for k_ in range(K):
        X_tr[f"{lvl}_prior{k_}"] = P[:, k_]
    Pl, Ph = apply(d_lb, X_lb), apply(d_hd, X_hd)
    for k_ in range(K):
        X_lb[f"{lvl}_prior{k_}"] = Pl[:, k_]
        X_hd[f"{lvl}_prior{k_}"] = Ph[:, k_]
print(f"with priors: {X_tr.shape[1]} cols ({time.time() - t0:.0f}s)", flush=True)

cnt = np.bincount(ytr[i_fit], minlength=K).astype(float) + 1
cw = np.clip((cnt.sum() / (K * cnt)) ** 0.5, 1, None)
cw /= cw.min()
Y = {"val": ytr[i_val], "open": ylb, "hidden": yhd}


def report(name, P):
    row = [f"{name:34s}"]
    for k in ("val", "open", "hidden"):
        pr = P[k].argmax(1)
        row.append(f"{k}={penalty_score(Y[k], pr, A):.4f}/F1m={f1_score(Y[k], pr, average='macro'):.3f}")
    print(" | ".join(row), flush=True)


def run_xgb(cols, params, seed=0, dev="cuda"):
    p = dict(objective="multi:softprob", num_class=K, eval_metric="mlogloss", tree_method="hist", device=dev, max_bin=128, seed=seed, **params)
    dfit = xgb.DMatrix(X_tr.iloc[i_fit][cols], ytr[i_fit], weight=cw[ytr[i_fit]])
    bst = xgb.train(p, dfit, 2000, evals=[(xgb.DMatrix(X_tr.iloc[i_val][cols], ytr[i_val]), "val")], early_stopping_rounds=60, verbose_eval=False)
    it = (0, bst.best_iteration + 1)
    out = {k: bst.predict(xgb.DMatrix(X[cols]), iteration_range=it) for k, X in (("val", X_tr.iloc[i_val]), ("open", X_lb), ("hidden", X_hd))}
    return out, bst.best_iteration + 1


V3 = dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)
V3D = dict(max_depth=8, learning_rate=0.05, subsample=0.7, colsample_bytree=0.4, min_child_weight=100, reg_lambda=20, reg_alpha=1, gamma=0.5)
allc = list(X_tr.columns)
v1c = allc[:88]
nopr = [c for c in allc if "_prior" not in c]
res = {}
for name, cols, prm in (("xgb v1 feats (ref)", v1c, V3), ("xgb v2 feats no priors", nopr, V3), ("xgb v2 feats + priors", allc, V3), ("xgb v2 feats + priors, deeper", allc, V3D)):
    t1 = time.time()
    res[name], it = run_xgb(cols, prm)
    report(f"{name} (it={it}, {time.time() - t1:.0f}s)", res[name])

best_name = max([n for n in res if n != "xgb v1 feats (ref)"], key=lambda n: penalty_score(Y["val"], res[n]["val"].argmax(1), A) + penalty_score(Y["open"], res[n]["open"].argmax(1), A))
print("best by val+open:", best_name, flush=True)
bp = V3D if "deeper" in best_name else V3
bc = nopr if "no priors" in best_name else allc
seeds = [run_xgb(bc, bp, seed=s)[0] for s in (1, 2, 3)] + [res[best_name]]
ens = {k: np.mean([s[k] for s in seeds], 0) for k in Y}
report("xgb x4 seeds", ens)

t1 = time.time()
lm = lgb.LGBMClassifier(objective="multiclass", n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=200, feature_fraction=0.4,
                        bagging_fraction=0.7, bagging_freq=1, reg_lambda=20, reg_alpha=1, verbose=-1, random_state=0, n_jobs=-1)
lm.fit(X_tr.iloc[i_fit][bc], ytr[i_fit], sample_weight=cw[ytr[i_fit]], eval_set=[(X_tr.iloc[i_val][bc], ytr[i_val])], callbacks=[lgb.early_stopping(60, verbose=False)])
def full(P):
    o = np.zeros((len(P), K), np.float32); o[:, lm.classes_] = P; return o
lg = {k: full(lm.predict_proba(X[bc])) for k, X in (("val", X_tr.iloc[i_val]), ("open", X_lb), ("hidden", X_hd))}
report(f"lightgbm (it={lm.best_iteration_}, {time.time() - t1:.0f}s)", lg)
ens2 = {k: 0.5 * ens[k] + 0.5 * lg[k] for k in Y}
report("xgb x4 + lightgbm (50/50)", ens2)
bayes = {k: np.eye(K)[(ens2[k] @ A).argmin(1)] for k in Y}
report("xgb x4 + lightgbm + Bayes decision", bayes)
np.savez_compressed(RES + r"\baseline_v2.npz", **{f"p_{k}": ens2[k] for k in Y}, y_val=Y["val"], y_open=Y["open"], y_hidden=Y["hidden"])
print(f"done ({time.time() - t0:.0f}s)", flush=True)
