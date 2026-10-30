"""RQ3: does a more accurate / differently-built model change CP coverage and set size?
Same rep-0 folds, same fit/es/cal/test wells as 06b_block_save.py. To keep CPU families affordable:
  train rows: every 5th row of fit wells; calibration/test rows: every 3rd row (all families, incl. xgb_sub).
Families: xgb_sub (GPU), lightgbm, extratrees, mlp.  Class weights (sqrt inverse frequency) are used where supported
(xgb, lightgbm, extratrees); sklearn MLP is unweighted."""
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, log_loss

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

FAMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["xgb_sub", "lightgbm", "extratrees", "mlp"]
F_CAL, F_ES = 0.35, 0.10
S_TR, S_EV = 5, 3
OUTCSV = RES + r"\families_rows.csv"

tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, True, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
widx = {w: np.where(wells == w)[0] for w in uw}
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"],
          "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
sizes = [len(v) for v in folds_block.values()]
rep = 0
perm = list(np.random.default_rng(100 + rep).permutation(uw))
cuts = np.cumsum([0] + sizes)
folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}
Xv = X.values.astype(np.float32)

done = set()
if os.path.exists(OUTCSV):
    d0 = pd.read_csv(OUTCSV)
    done = set(zip(d0.family, d0.scheme, d0.fold))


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


def full(m, P):
    """expand predict_proba to all N_CLASS columns (a class absent from the subsampled fit set gets probability 0)."""
    out = np.zeros((len(P), N_CLASS), dtype=np.float32)
    out[:, np.asarray(m.classes_, dtype=int)] = P
    return out


def ece(P, yt, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1.0 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == yt[m]).mean() - conf[m].mean())
    return e


def fit_predict(fam, i_fit, i_es, i_cal, i_te):
    cnt = np.bincount(y[i_fit], minlength=N_CLASS).astype(float) + 1
    cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
    cw /= cw.min()
    Xf, yf, wf = Xv[i_fit], y[i_fit], cw[y[i_fit]]
    Xe, ye = Xv[i_es], y[i_es]
    if fam == "xgb_sub":
        p = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist", device="cuda", max_bin=128,
                 max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5, min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5, seed=0)
        bst = xgb.train(p, xgb.DMatrix(Xf, yf, weight=wf), 1500, evals=[(xgb.DMatrix(Xe, ye), "es")], early_stopping_rounds=60, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        return bst.predict(xgb.DMatrix(Xv[i_cal]), iteration_range=it), bst.predict(xgb.DMatrix(Xv[i_te]), iteration_range=it), it[1]
    if fam == "lightgbm":
        keep = np.isin(ye, np.unique(yf))  # early-stopping labels must be seen in training
        m = lgb.LGBMClassifier(objective="multiclass", n_estimators=1500, learning_rate=0.05, num_leaves=48, min_child_samples=100,
                               feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, reg_lambda=10, reg_alpha=1, verbose=-1, random_state=0, n_jobs=-1)
        m.fit(Xf, yf, sample_weight=wf, eval_set=[(Xe[keep], ye[keep])], callbacks=[lgb.early_stopping(50, verbose=False)])
        return full(m, m.predict_proba(Xv[i_cal])), full(m, m.predict_proba(Xv[i_te])), int(m.best_iteration_ or m.n_estimators)
    if fam == "extratrees":
        m = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=0)
        m.fit(Xf, yf, sample_weight=wf)
        return full(m, m.predict_proba(Xv[i_cal])), full(m, m.predict_proba(Xv[i_te])), 100
    if fam == "mlp":
        mu, sd = np.nanmean(Xf, 0), np.nanstd(Xf, 0) + 1e-6
        prep = lambda M: np.nan_to_num((M - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10)
        m = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, batch_size=1024, early_stopping=True, validation_fraction=0.1,
                          n_iter_no_change=5, max_iter=40, random_state=0)
        m.fit(prep(Xf), yf)
        return full(m, m.predict_proba(prep(Xv[i_cal]))), full(m, m.predict_proba(prep(Xv[i_te]))), m.n_iter_
    raise ValueError(fam)


rows = []
t0 = time.time()
for scheme, folds in (("block", folds_block), ("randwell", folds_rand)):
    for fold, test_w in folds.items():
        rng = np.random.default_rng(1000 * rep + zlib.crc32(fold.encode()) % 997)
        rest = list(rng.permutation([w for w in uw if w not in set(test_w)]))
        n_cal, n_es = int(round(F_CAL * len(rest))), int(round(F_ES * len(rest)))
        cal_w, es_w, fit_w = rest[:n_cal], rest[n_cal:n_cal + n_es], rest[n_cal + n_es:]
        ix = lambda ws, s: np.concatenate([widx[w][::s] for w in ws])
        i_fit, i_es, i_cal, i_te = ix(fit_w, S_TR), ix(es_w, S_TR), ix(cal_w, S_EV), ix(test_w, S_EV)
        yc, yt, wc, wt = y[i_cal], y[i_te], wells[i_cal], wells[i_te]
        for fam in FAMS:
            if (fam, scheme, fold) in done:
                continue
            t1 = time.time()
            try:
                pc, pt, it = fit_predict(fam, i_fit, i_es, i_cal, i_te)
            except Exception as e:  # keep going, record the failure
                print(f"FAIL {fam} {scheme} {fold}: {e}", flush=True)
                continue
            sc = 1 - pc[np.arange(len(yc)), yc]
            units = [sc[wc == w] for w in np.unique(wc)]
            pred = pt.argmax(1)
            base = dict(family=fam, scheme=scheme, fold=fold, iters=it, n_fit=len(i_fit), n_test=len(i_te),
                        penalty=penalty_score(yt, pred, A), acc=float((pred == yt).mean()),
                        macro_f1=f1_score(yt, pred, average="macro"), logloss=log_loss(yt, np.clip(pt, 1e-7, 1), labels=list(range(N_CLASS))),
                        ece=ece(pt, yt), secs=time.time() - t1)
            for a in (0.1, 0.05):
                for meth, q in (("pooled", cq(sc, a)), ("crc_well", crc_units(units, a))):
                    S = (1 - pt) <= q
                    cov = S[np.arange(len(yt)), yt]
                    size = S.sum(1)
                    pw = [cov[wt == w].mean() for w in test_w]
                    rows.append(dict(base, alpha=a, method=meth, cov_w=np.mean(pw), cov_s=cov.mean(), size=size.mean(), single=(size == 1).mean(),
                                     share_wells_lt80=float(np.mean(np.array(pw) < 0.8))))
            print(f"{fam:10s} {scheme:8s} {fold:6s} pen={base['penalty']:.3f} acc={base['acc']:.3f} ece={base['ece']:.3f} it={it} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUTCSV, mode="a", header=not os.path.exists(OUTCSV), index=False)
            rows = []
print("finished", flush=True)
