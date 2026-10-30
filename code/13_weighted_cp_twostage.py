"""(A) Weighted conformal prediction for covariate shift (Tibshirani et al. 2019 style) on saved fold scores.
    Density ratio w(x) = P(test|x)/P(cal|x) is estimated with a LightGBM classifier on the 12 predicted class
    probabilities (unlabeled test inputs only), i.e. shift in score space.  Test-point mass approximated by mean(w).
(B) Two-stage (fold -> well) bootstrap for the well-averaged coverage of pooled / crc_well / weighted."""
import glob
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, N_CLASS

ALPHAS = (0.1, 0.05)
files = [f for f in sorted(glob.glob(RES + r"\scores\*_*_*.npz")) if "wells_list" not in f]
rng = np.random.default_rng(0)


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


def wquant(s, w, a):
    o = np.argsort(s)
    cw = np.cumsum(w[o]) / (w.sum() + w.mean())
    i = np.searchsorted(cw, 1 - a - 1e-12)
    return s[o][i] if i < len(s) else np.inf


def feats(P):
    srt = np.sort(P, axis=1)
    ent = -(P * np.log(P + 1e-9)).sum(1, keepdims=True)
    return np.hstack([P, srt[:, -1:], srt[:, -2:-1], ent])


rows, wrows = [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    ste = Pte[np.arange(len(yt)), yt]
    # density-ratio estimate (cross-fitted over calibration wells to avoid in-sample weights)
    ic = rng.choice(len(pc), min(len(pc), 60000), replace=False)
    it = rng.choice(len(pt), min(len(pt), 60000), replace=False)
    Xd = np.vstack([feats(pc[ic]), feats(pt[it])])
    yd = np.r_[np.zeros(len(ic)), np.ones(len(it))]
    clf = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, learning_rate=0.1, min_child_samples=200, verbose=-1, n_jobs=-1, random_state=0)
    clf.fit(Xd, yd)
    pr = np.clip(clf.predict_proba(feats(pc))[:, 1], 0.02, 0.98)
    w = np.clip((pr / (1 - pr)) * (len(ic) / len(it)), 0.05, 20.0)
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    units = [sc[wc == k] for k in cal_wells]
    for a in ALPHAS:
        qs = {"pooled": cq(sc, a), "crc_well": crc_units(units, a), "weighted": wquant(sc, w, a)}
        for meth, q in qs.items():
            cov = ste <= q
            size = (Pte <= q).sum(1) if np.isfinite(q) else np.full(len(ste), N_CLASS)
            for k in test_wells:
                m = wt == k
                wrows.append((scheme, int(rep), fold, a, meth, int(k), cov[m].mean(), size[m].mean()))
            pw = np.array([cov[wt == k].mean() for k in test_wells])
            rows.append(dict(scheme=scheme, rep=int(rep), fold=fold, alpha=a, method=meth, cov_w=pw.mean(), cov_s=cov.mean(),
                             size=size.mean(), ess=ess, wmax=w.max(), lt80=(pw < 0.8).mean()))
    if (fi + 1) % 6 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

R = pd.DataFrame(rows)
Wd = pd.DataFrame(wrows, columns=["scheme", "rep", "fold", "alpha", "method", "well", "cov", "size"])
R.to_csv(RES + r"\weighted_cp_rows.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== (A) weighted CP vs pooled vs crc_well; mean over 12 folds; ess = effective sample fraction of weights ===")
g = R.groupby(["alpha", "scheme", "method"]).agg(cov_w=("cov_w", "mean"), cov_s=("cov_s", "mean"), size=("size", "mean"), lt80=("lt80", "mean"), ess=("ess", "mean"), wmax=("wmax", "mean"))
print(g.round(3).to_string())

print("\n=== (B) two-stage bootstrap (resample fold-rep clusters, then wells within cluster); 5000 resamples ===")
def two_stage(df, nb=5000):
    cl = {k: g["cov"].values for k, g in df.groupby(["rep", "fold"])}
    keys = list(cl)
    out = np.empty(nb)
    for b in range(nb):
        pick = rng.integers(0, len(keys), len(keys))
        vals = [rng.choice(cl[keys[i]], len(cl[keys[i]])) for i in pick]
        out[b] = np.concatenate(vals).mean()
    return np.percentile(out, [2.5, 97.5])
rows2 = []
for (a, meth, s), d in Wd.groupby(["alpha", "method", "scheme"]):
    per = d.groupby(["rep", "fold", "well"])["cov"].mean().reset_index()
    lo, hi = two_stage(per)
    rows2.append((a, meth, s, per["cov"].mean(), lo, hi))
T = pd.DataFrame(rows2, columns=["alpha", "method", "scheme", "cov_w", "lo", "hi"])
print(T.round(3).to_string(index=False))
T.to_csv(RES + r"\two_stage_bootstrap.csv", index=False)

print("\n=== (B2) block - randwell difference, two-stage bootstrap, schemes resampled independently (unpaired) ===")
def two_stage_draw(df):
    cl = [g["cov"].values for _, g in df.groupby(["rep", "fold"])]
    pick = rng.integers(0, len(cl), len(cl))
    return np.concatenate([rng.choice(cl[i], len(cl[i])) for i in pick]).mean()
for a in ALPHAS:
    for meth in ("pooled", "crc_well", "weighted"):
        d = Wd[(Wd.alpha == a) & (Wd.method == meth)]
        pb = d[d.scheme == "block"].groupby(["rep", "fold", "well"])["cov"].mean().reset_index()
        pr_ = d[d.scheme == "randwell"].groupby(["rep", "fold", "well"])["cov"].mean().reset_index()
        diffs = np.array([two_stage_draw(pb) - two_stage_draw(pr_) for _ in range(4000)])
        print(f"alpha={a} {meth:9s} diff={pb['cov'].mean() - pr_['cov'].mean():+.3f}  95% CI [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
