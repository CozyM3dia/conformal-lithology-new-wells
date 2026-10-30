"""Does split-CP coverage hold when the test wells come from a different NPD quadrant?
Pools all 118 wells. Scheme 'block' = leave-quadrant-group-out; scheme 'randwell' = random wells with the
same fold sizes. In every fold: fit wells / early-stopping wells / calibration wells / test wells are disjoint."""
import sys
import time
import zlib
import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
CFG_NAME = sys.argv[3] if len(sys.argv) > 3 else "V3"
CFGS = {
    "V0": (False, False, dict(max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)),
    "V3": (True, True, dict(max_depth=6, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5,
                            min_child_weight=50, reg_lambda=10, reg_alpha=1, gamma=0.5)),
}
WN, UCW, EXTRA = CFGS[CFG_NAME]
ALPHAS = (0.1, 0.05)

tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, True, WN)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"],
          "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
print({g: len(v) for g, v in folds_block.items()}, "wells total", len(uw), flush=True)
widx = {w: np.where(wells == w)[0] for w in uw}


def cq(s, alpha):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")


def run_fold(scheme, fold, test_w, rep, rng):
    rest = [w for w in uw if w not in set(test_w)]
    rest = list(rng.permutation(rest))
    n_cal, n_es = int(round(0.15 * len(rest))), int(round(0.10 * len(rest)))
    cal_w, es_w, fit_w = rest[:n_cal], rest[n_cal:n_cal + n_es], rest[n_cal + n_es:]
    ix = lambda ws: np.concatenate([widx[w] for w in ws])
    i_fit, i_es, i_cal, i_te = ix(fit_w), ix(es_w), ix(cal_w), ix(test_w)
    cnt = np.bincount(y[i_fit], minlength=N_CLASS).astype(float) + 1
    cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
    cw = cw / cw.min()
    p = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss", tree_method="hist",
             device=DEV, max_bin=128, seed=rep, **EXTRA)
    dfit = xgb.DMatrix(X.iloc[i_fit], y[i_fit], weight=cw[y[i_fit]] if UCW else None)
    des = xgb.DMatrix(X.iloc[i_es], y[i_es])
    bst = xgb.train(p, dfit, num_boost_round=1500, evals=[(des, "es")], early_stopping_rounds=60, verbose_eval=False)
    it = (0, bst.best_iteration + 1)
    pc = bst.predict(xgb.DMatrix(X.iloc[i_cal]), iteration_range=it)
    pt = bst.predict(xgb.DMatrix(X.iloc[i_te]), iteration_range=it)
    yc, yt, wt = y[i_cal], y[i_te], wells[i_te]
    sc = 1 - pc[np.arange(len(yc)), yc]
    pen = penalty_score(yt, pt.argmax(1), A)
    acc = float((pt.argmax(1) == yt).mean())
    rows, pcls, pwell = [], [], []
    for a in ALPHAS:
        q = cq(sc, a)
        qk = np.full(N_CLASS, q)
        for k in range(N_CLASS):
            sk = sc[yc == k]
            if len(sk) >= 30:
                qk[k] = cq(sk, a)
        for meth, thr in (("LAC", np.full(N_CLASS, q)), ("Mondrian", qk)):
            S = (1 - pt) <= thr[None, :]
            cov = S[np.arange(len(yt)), yt]
            sz = S.sum(1)
            rows.append(dict(scheme=scheme, fold=fold, rep=rep, alpha=a, method=meth, n_test=len(yt), n_wells=len(test_w),
                             cov=cov.mean(), size=sz.mean(), single=(sz == 1).mean(), empty=(sz == 0).mean(),
                             penalty=pen, acc=acc, iters=bst.best_iteration + 1))
            for k in range(N_CLASS):
                m = yt == k
                if m.any():
                    pcls.append(dict(scheme=scheme, fold=fold, rep=rep, alpha=a, method=meth, cls=INV_MAP[k], n=int(m.sum()), cov=float(cov[m].mean())))
            for w in test_w:
                m = wt == w
                pwell.append(dict(scheme=scheme, fold=fold, rep=rep, alpha=a, method=meth, well=w, n=int(m.sum()), cov=float(cov[m].mean())))
    return rows, pcls, pwell


R, PC, PW = [], [], []
sizes = [len(v) for v in folds_block.values()]
t0 = time.time()
for rep in range(REPS):
    rng = np.random.default_rng(100 + rep)
    perm = list(rng.permutation(uw))
    cuts = np.cumsum([0] + sizes)
    folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}
    for scheme, folds in (("block", folds_block), ("randwell", folds_rand)):
        for fold, test_w in folds.items():
            r, pc_, pw_ = run_fold(scheme, fold, test_w, rep, np.random.default_rng(1000 * rep + zlib.crc32(fold.encode()) % 997))
            R += r; PC += pc_; PW += pw_
            a1 = [x for x in r if x["alpha"] == 0.1 and x["method"] == "LAC"][0]
            print(f"rep{rep} {scheme:8s} {fold:6s} nW={len(test_w):2d} cov90={a1['cov']:.3f} size={a1['size']:.2f} pen={a1['penalty']:.3f} iters={a1['iters']} t={time.time() - t0:.0f}s", flush=True)
pd.DataFrame(R).to_csv(RES + rf"\block_cp_rows_{CFG_NAME}.csv", index=False)
pd.DataFrame(PC).to_csv(RES + rf"\block_cp_perclass_{CFG_NAME}.csv", index=False)
pd.DataFrame(PW).to_csv(RES + rf"\block_cp_perwell_{CFG_NAME}.csv", index=False)
print("saved", flush=True)
