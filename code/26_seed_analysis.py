"""Seed/repetition variation of the headline FORCE numbers. Reps 0-1 come from results/scores, reps 2-4 from results/scores_seeds.
Per (scheme, rep, fold, alpha): well-averaged coverage of pooled / crc_well / mond_pooled / mond_crc_fb and class-wise pair coverage.
Outputs: per-rep table, across-rep sd, well-level bootstrap CI (wells resampled; each well averaged over reps), block-minus-random difference."""
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, INV_MAP, N_CLASS

MIN_N = 20
ALPHAS = (0.1, 0.05)
METHODS = ("pooled", "crc_well", "mond_pooled", "mond_crc_fb")
DIRS = [RES + r"\scores", RES + r"\scores_seeds"]
KEY_CLASSES = (65030, 80000, 90000, 99000)
rng = np.random.default_rng(0)
pd.set_option("display.width", 230)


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


files = []
for d in DIRS:
    files += [f for f in sorted(glob.glob(d + r"\*_*_*.npz")) if "wells_list" not in f]
FIX = len(sys.argv) > 1 and sys.argv[1] == "fix"   # replace the 3 degenerate rep-3 folds by the refits of 34_fix_rep3.py
if FIX:
    fixed = {os.path.basename(f) for f in glob.glob(RES + r"\scores_seeds_fix\*.npz")}
    files = [f for f in files if os.path.basename(f) not in fixed] + sorted(glob.glob(RES + r"\scores_seeds_fix\*.npz"))
    print("refit folds used:", sorted(fixed))
EXCL = len(sys.argv) > 1 and sys.argv[1] == "excl"   # drop folds whose early stopping gave < 40 boosting rounds (degenerate fits)
if EXCL:
    files = [f for f in files if int(np.load(f)["iters"]) >= 40]
print("files:", len(files), flush=True)

W, C, S = [], [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    rep = int(rep)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    units_all = [sc[wc == w] for w in cal_wells]
    units_k = {k: [sc[(wc == w) & (yc == k)] for w in cal_wells if ((wc == w) & (yc == k)).sum() >= MIN_N] for k in range(N_CLASS)}
    for a in ALPHAS:
        q_pool, q_crc = cq(sc, a), crc_units(units_all, a)
        mp, mf = np.full(N_CLASS, q_pool), np.full(N_CLASS, q_crc)
        for k in range(N_CLASS):
            sk = sc[yc == k]
            if len(sk) >= 30:
                mp[k] = cq(sk, a)
            qk = crc_units(units_k[k], a)
            if np.isfinite(qk):
                mf[k] = qk
        thr = {"pooled": np.full(N_CLASS, q_pool), "crc_well": np.full(N_CLASS, q_crc), "mond_pooled": mp, "mond_crc_fb": mf}
        for meth, t in thr.items():
            Sset = Pte <= t[None, :]
            cov = Sset[np.arange(len(yt)), yt]
            size = Sset.sum(1)
            S.append(dict(scheme=scheme, rep=rep, fold=fold, alpha=a, method=meth, size=size.mean(), single=(size == 1).mean()))
            for w in test_wells:
                m = wt == w
                W.append((scheme, rep, fold, a, meth, int(w), cov[m].mean()))
            for k in range(N_CLASS):
                if INV_MAP[k] not in KEY_CLASSES:
                    continue
                for w in np.unique(wt[yt == k]):
                    m = (yt == k) & (wt == w)
                    if m.sum() >= MIN_N:
                        C.append((scheme, rep, fold, a, meth, INV_MAP[k], int(w), cov[m].mean()))
    if (fi + 1) % 10 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

W = pd.DataFrame(W, columns=["scheme", "rep", "fold", "alpha", "method", "well", "cov"])
C = pd.DataFrame(C, columns=["scheme", "rep", "fold", "alpha", "method", "cls", "well", "cov"])
S = pd.DataFrame(S)
TAG = "_excl" if EXCL else ("_fix" if FIX else "")
W.to_csv(RES + rf"\seed_wells{TAG}.csv", index=False)
C.to_csv(RES + rf"\seed_classes{TAG}.csv", index=False)
reps = sorted(W.rep.unique())
print("reps:", reps)

print("\n=== per-rep well-averaged coverage (every test well once per rep/scheme) ===")
P = W.groupby(["alpha", "scheme", "method", "rep"])["cov"].mean().unstack("rep").round(3)
P["mean"] = P[reps].mean(axis=1).round(3)
P["sd_rep"] = P[reps].std(axis=1, ddof=1).round(4)
P["min"] = P[reps].min(axis=1)
P["max"] = P[reps].max(axis=1)
print(P.to_string())

print("\n=== set size / singleton by rep-mean (mean over reps and folds) ===")
print(S.groupby(["alpha", "scheme", "method"])[["size", "single"]].mean().round(3).to_string())

B = 3000
print("\n=== well-level bootstrap CI (118 wells resampled; each well averaged over reps), 95% ===")
wide = W.groupby(["alpha", "scheme", "method", "well"])["cov"].mean().unstack("well")
idx = rng.integers(0, wide.shape[1], size=(B, wide.shape[1]))
boot = {}
for key, row in wide.iterrows():
    v = row.values
    boot[key] = v[idx].mean(1)
    lo, hi = np.percentile(boot[key], [2.5, 97.5])
    print(f"alpha={key[0]} {key[1]:8s} {key[2]:12s} {v.mean():.3f} [{lo:.3f}, {hi:.3f}]")
print("\n--- block minus randwell, paired by well (same bootstrap indices) ---")
for a in ALPHAS:
    for meth in METHODS:
        d = boot[(a, "block", meth)] - boot[(a, "randwell", meth)]
        est = wide.loc[(a, "block", meth)].mean() - wide.loc[(a, "randwell", meth)].mean()
        print(f"alpha={a} {meth:12s} {est:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

print("\n=== per-rep block-minus-randwell (well-averaged), alpha=0.1 ===")
for meth in METHODS:
    x = P.loc[(0.1, "block", meth), reps].values - P.loc[(0.1, "randwell", meth), reps].values
    print(f"{meth:12s}", np.round(x, 3), f"mean {x.mean():+.3f} sd {x.std(ddof=1):.3f}")

print("\n=== per-rep two-stage bootstrap of block cov (wells within rep), alpha=0.1 ===")
for meth in ("pooled", "crc_well"):
    for r in reps:
        v = W[(W.alpha == 0.1) & (W.scheme == "block") & (W.method == meth) & (W.rep == r)].groupby("well")["cov"].mean().values
        bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
        print(f"{meth:9s} rep{r}: {v.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  (CI contains 0.90: {np.percentile(bs, 2.5) <= 0.9 <= np.percentile(bs, 97.5)})")

print("\n=== class-wise pair coverage (block, alpha=0.1): per rep ===")
Cc = C[(C.alpha == 0.1) & (C.scheme == "block")]
T = Cc.groupby(["cls", "method", "rep"])["cov"].mean().unstack("rep").round(3)
T["mean"] = T[reps].mean(axis=1).round(3)
T["sd_rep"] = T[reps].std(axis=1, ddof=1).round(3)
print(T.loc[T.index.get_level_values("method").isin(["pooled", "mond_crc_fb"])].to_string())
