"""FORCE baseline, selection by grouped (well-level) 6-fold CV on the 108 labelled wells of train+open; hidden is touched once at the end.
Variants: A = v1 feats (88 cols), B = v2 feats (142), C = v2 + leave-one-well-out formation/group class priors (166).
Fixed 200 boosting rounds (lr 0.05) for every fit so CV does not need a nested early stop. Decisions: argmax and Bayes (min expected penalty)."""
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

KEY = ["GR", "RHOB", "NPHI", "DTC", "RDEP", "PEF"]
K = N_CLASS
ROUNDS = 200
PRM = dict(objective="multi:softprob", num_class=K, eval_metric="mlogloss", tree_method="hist", device="cuda", max_bin=128, seed=0,
           max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)


def build_v2(df, cm):
    df, X = build_features(df, cm, True, True)
    gw = X[[c + "_wz" for c in KEY]].groupby(df["WELL"], sort=False)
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
    return df, pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


class Priors:
    """class prior per FORMATION/GROUP code from the fit wells; LOWO for the fit rows themselves."""
    def __init__(self, X, wells, y, a=5.0):
        self.a, self.t = a, {}
        self.glob = np.bincount(y, minlength=K) / len(y)
        for lvl in ("FORMATION", "GROUP"):
            col = X[lvl].values.astype(int)
            T = np.zeros((col.max() + 3, K))
            np.add.at(T, (col + 1, y), 1)
            self.t[lvl] = T
        self.fit_cols = {lvl: X[lvl].values.astype(int) for lvl in self.t}
        self.fit_wells, self.fit_y = wells, y

    def lowo(self):
        out = {}
        for lvl, T in self.t.items():
            col = self.fit_cols[lvl]
            P = np.zeros((len(col), K), np.float32)
            for (w_, c_), rows in pd.DataFrame({"w": self.fit_wells, "c": col}).groupby(["w", "c"]).indices.items():
                t = T[c_ + 1] - np.bincount(self.fit_y[rows], minlength=K)
                P[rows] = (t + self.a * self.glob) / (t.sum() + self.a)
            out[lvl] = P
        return out

    def apply(self, X):
        out = {}
        for lvl, T in self.t.items():
            c = np.clip(X[lvl].values.astype(int) + 1, 0, T.shape[0] - 1)
            t = T[c]
            out[lvl] = ((t + self.a * self.glob) / (t.sum(1, keepdims=True) + self.a)).astype(np.float32)
        return out


def add_priors(X, pri):
    X = X.copy()
    for lvl, P in pri.items():
        for k in range(K):
            X[f"{lvl}_prior{k}"] = P[:, k]
    return X


t0 = time.time()
tr, lb, hd, A = load_all()
cm = fit_cat_maps(pd.concat([tr, lb]))
d_all, X_all = build_v2(pd.concat([tr, lb], ignore_index=True), cm)
d_hd, X_hd = build_v2(hd, cm)
y_all, y_hd = encode_labels(d_all), encode_labels(d_hd)
w_all = d_all["WELL"].values
uw = pd.Series(w_all).drop_duplicates().tolist()
print(f"features: {X_all.shape[1]} cols; wells {len(uw)}; rows {len(y_all):,}  ({time.time() - t0:.0f}s)", flush=True)
v1cols = list(X_all.columns[:88])
v2cols = list(X_all.columns)
cw_of = lambda yy: np.clip((np.bincount(yy, minlength=K) + 1).sum() / (K * (np.bincount(yy, minlength=K) + 1)) ** 1, 1, None) ** 0.5


def class_w(yy):
    c = np.bincount(yy, minlength=K).astype(float) + 1
    w = np.clip((c.sum() / (K * c)) ** 0.5, 1, None)
    return w / w.min()


def fit_predict(variant, X_fit, y_fit, wells_fit, X_eval_list):
    cols = v1cols if variant == "A" else v2cols
    if variant == "C":
        pri = Priors(X_fit, wells_fit, y_fit)
        Xf = add_priors(X_fit[v2cols], pri.lowo())
        Xes = [add_priors(X[v2cols], pri.apply(X)) for X in X_eval_list]
    else:
        Xf, Xes = X_fit[cols], [X[cols] for X in X_eval_list]
    bst = xgb.train(PRM, xgb.DMatrix(Xf, y_fit, weight=class_w(y_fit)[y_fit]), ROUNDS)
    return [bst.predict(xgb.DMatrix(X)) for X in Xes]


rng = np.random.default_rng(0)
perm = list(rng.permutation(uw))
folds = [perm[i::6] for i in range(6)]
rows, oof = [], {v: np.zeros((len(y_all), K), np.float32) for v in "ABC"}
for fi, test_w in enumerate(folds):
    te = np.isin(w_all, test_w)
    fit = ~te
    for v in "ABC":
        t1 = time.time()
        (P,) = fit_predict(v, X_all[fit], y_all[fit], w_all[fit], [X_all[te]])
        oof[v][te] = P
        rows.append(dict(fold=fi, variant=v, rule="argmax", penalty=penalty_score(y_all[te], P.argmax(1), A)))
        rows.append(dict(fold=fi, variant=v, rule="bayes", penalty=penalty_score(y_all[te], (P @ A).argmin(1), A)))
        print(f"cv fold {fi} variant {v}: argmax {rows[-2]['penalty']:.4f} bayes {rows[-1]['penalty']:.4f} ({time.time() - t1:.0f}s; total {time.time() - t0:.0f}s)", flush=True)
ens = (oof["A"] + oof["B"] + oof["C"]) / 3
for fi, test_w in enumerate(folds):
    te = np.isin(w_all, test_w)
    for rule, f in (("argmax", lambda P: P.argmax(1)), ("bayes", lambda P: (P @ A).argmin(1))):
        rows.append(dict(fold=fi, variant="ABC-avg", rule=rule, penalty=penalty_score(y_all[te], f(ens[te]), A)))
R = pd.DataFrame(rows)
R.to_csv(RES + r"\baseline_cv_folds.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== 6-fold grouped CV on 108 wells (train+open): mean penalty per fold, and pooled over all held-out rows ===")
pooled = {}
for v, P in list(oof.items()) + [("ABC-avg", ens)]:
    for rule, f in (("argmax", lambda P: P.argmax(1)), ("bayes", lambda P: (P @ A).argmin(1))):
        pooled[(v, rule)] = penalty_score(y_all, f(P), A)
M = R.groupby(["variant", "rule"])["penalty"].agg(["mean", "std", "min", "max"]).round(4)
M["pooled"] = pd.Series({k: round(v, 4) for k, v in pooled.items()})
print(M.to_string())
print("\n=== paired fold differences vs variant A (argmax) ===")
base = R[(R.variant == "A") & (R.rule == "argmax")].set_index("fold").penalty
for v in ("B", "C", "ABC-avg"):
    for rule in ("argmax", "bayes"):
        d = (R[(R.variant == v) & (R.rule == rule)].set_index("fold").penalty - base)
        print(f"  {v:8s} {rule:6s} mean diff {d.mean():+.4f}  (folds better: {int((d > 0).sum())}/6; min {d.min():+.3f}, max {d.max():+.3f})")

# ---- final models on all 108 labelled wells, hidden evaluated once ----
print("\n=== FINAL: trained on train+open (108 wells), evaluated once on hidden ===", flush=True)
fin = {}
for v in "ABC":
    t1 = time.time()
    (fin[v],) = fit_predict(v, X_all, y_all, w_all, [X_hd])
    print(f"  variant {v}: argmax {penalty_score(y_hd, fin[v].argmax(1), A):.4f}  bayes {penalty_score(y_hd, (fin[v] @ A).argmin(1), A):.4f}  ({time.time() - t1:.0f}s)", flush=True)
fe = (fin["A"] + fin["B"] + fin["C"]) / 3
print(f"  ABC-avg  : argmax {penalty_score(y_hd, fe.argmax(1), A):.4f}  bayes {penalty_score(y_hd, (fe @ A).argmin(1), A):.4f}", flush=True)
np.savez_compressed(RES + r"\baseline_cv_final.npz", **{f"p_hidden_{v}": p for v, p in fin.items()}, y_hidden=y_hd)
print(f"done ({time.time() - t0:.0f}s)", flush=True)
