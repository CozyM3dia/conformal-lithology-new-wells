"""(1) Sensitivity of class-conditional well-unit calibration to MIN_N_CAL (min samples of class k in a calibration
well for that well to count as a unit) and of the reported numbers to MIN_N_TEST (min samples of class k in a test well
for the (well, class) pair to count).  (2) Well-level (cluster) bootstrap CIs; block-vs-randwell difference is paired
by well, because every one of the 118 wells is a test well exactly once per scheme and repetition."""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, INV_MAP, N_CLASS

MIN_CAL = (5, 20, 50, 100, 200)
ALPHAS = (0.1, 0.05)
METHODS = ("lac_pooled", "crc_well", "mond_pooled", "mond_crc_fb")
B = 2000
files = [f for f in sorted(glob.glob(RES + r"\scores\*_*_*.npz")) if "wells_list" not in f]
wells_list = json.load(open(RES + r"\scores\wells_list.json"))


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


W, C, MK = [], [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    rep = int(rep)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    cal_wells = np.unique(wc)
    test_wells = np.unique(wt)
    units_all = [sc[wc == w] for w in cal_wells]
    cnt_wk = {(w, k): int(((wc == w) & (yc == k)).sum()) for w in cal_wells for k in range(N_CLASS)}
    for mn in MIN_CAL:
        units_k = {k: [sc[(wc == w) & (yc == k)] for w in cal_wells if cnt_wk[(w, k)] >= mn] for k in range(N_CLASS)}
        for k in range(N_CLASS):
            MK.append((scheme, rep, fold, mn, INV_MAP[k], len(units_k[k])))
        for a in ALPHAS:
            q_pool, q_crc = cq(sc, a), crc_units(units_all, a)
            thr = {"lac_pooled": np.full(N_CLASS, q_pool), "crc_well": np.full(N_CLASS, q_crc)}
            mp, mf = np.full(N_CLASS, q_pool), np.full(N_CLASS, q_crc)
            for k in range(N_CLASS):
                sk = sc[yc == k]
                if len(sk) >= 30:
                    mp[k] = cq(sk, a)
                qk = crc_units(units_k[k], a)
                if np.isfinite(qk):
                    mf[k] = qk
            thr.update({"mond_pooled": mp, "mond_crc_fb": mf})
            for meth in METHODS:
                if mn != 20 and meth in ("lac_pooled", "crc_well"):
                    continue  # these do not depend on MIN_N_CAL
                S = Pte <= thr[meth][None, :]
                cov = S[np.arange(len(yt)), yt]
                size = S.sum(1)
                for w in test_wells:
                    m = wt == w
                    W.append((scheme, rep, a, meth, mn, int(w), cov[m].mean(), size[m].mean(), (size[m] == 1).mean()))
                    for k in range(N_CLASS):
                        mk_ = m & (yt == k)
                        if mk_.sum() >= 5:
                            C.append((scheme, rep, a, meth, mn, int(w), INV_MAP[k], int(mk_.sum()), cov[mk_].mean()))
    if (fi + 1) % 6 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

Wd = pd.DataFrame(W, columns=["scheme", "rep", "alpha", "method", "min_cal", "well", "cov", "size", "single"])
Cd = pd.DataFrame(C, columns=["scheme", "rep", "alpha", "method", "min_cal", "well", "cls", "n", "cov"])
Mk = pd.DataFrame(MK, columns=["scheme", "rep", "fold", "min_cal", "cls", "m_k"])
Wd.to_csv(RES + r"\boot_wells.csv", index=False)
Cd.to_csv(RES + r"\boot_classes.csv", index=False)
rng = np.random.default_rng(0)
pd.set_option("display.width", 230)


def ci(v):
    idx = rng.integers(0, len(v), (B, len(v)))
    mm = v[idx].mean(1)
    return v.mean(), np.percentile(mm, 2.5), np.percentile(mm, 97.5)


def pair_ci(vb, vr):
    d = vb - vr
    return ci(d)


# ---------- (2a) well-level bootstrap, overall ----------
print("\n=== OVERALL well-averaged coverage with well-level bootstrap 95% CI (MIN_N_CAL=20) ===")
rows = []
for a in ALPHAS:
    for meth in METHODS:
        sub = Wd[(Wd.alpha == a) & (Wd.method == meth) & (Wd.min_cal == 20)]
        vec = {}
        for s in ("block", "randwell"):
            v = sub[sub.scheme == s].groupby("well")[["cov", "size", "single"]].mean().sort_index()
            vec[s] = v
            m, lo, hi = ci(v["cov"].values)
            rows.append((a, meth, s, len(v), m, lo, hi, v["size"].mean(), v["single"].mean(), (v["cov"] < 0.8).mean()))
        d, lo, hi = pair_ci(vec["block"]["cov"].values, vec["randwell"]["cov"].reindex(vec["block"].index).values)
        rows.append((a, meth, "block-randwell (paired by well)", len(vec["block"]), d, lo, hi, np.nan, np.nan, np.nan))
print(pd.DataFrame(rows, columns=["alpha", "method", "scheme", "wells", "cov", "ci_lo", "ci_hi", "size", "single", "share_wells<0.8"]).round(3).to_string(index=False))

# ---------- (2b) per class with bootstrap, MIN_N_TEST = 20 ----------
print("\n=== PER CLASS well-averaged coverage with well-level bootstrap CI; method mond_crc_fb vs lac_pooled; alpha=0.1; MIN_N_TEST=20; MIN_N_CAL=20 ===")
rows = []
for meth in ("lac_pooled", "mond_crc_fb"):
    sub = Cd[(Cd.alpha == 0.1) & (Cd.method == meth) & (Cd.min_cal == 20) & (Cd.n >= 20)]
    for k in sorted(sub.cls.unique()):
        vs = {}
        for s in ("block", "randwell"):
            v = sub[(sub.scheme == s) & (sub.cls == k)].groupby("well")["cov"].mean()
            vs[s] = v
            if len(v) >= 3:
                m, lo, hi = ci(v.values)
            else:
                m, lo, hi = v.mean(), np.nan, np.nan
            rows.append((meth, k, s, len(v), m, lo, hi))
        common = vs["block"].index.intersection(vs["randwell"].index)
        if len(common) >= 3:
            d, lo, hi = pair_ci(vs["block"][common].values, vs["randwell"][common].values)
            rows.append((meth, k, "block-randwell (paired)", len(common), d, lo, hi))
print(pd.DataFrame(rows, columns=["method", "class", "scheme", "wells", "cov", "ci_lo", "ci_hi"]).round(3).to_string(index=False))

# ---------- (1a) sensitivity to MIN_N_CAL ----------
print("\n=== SENSITIVITY to MIN_N_CAL (mond_crc_fb, alpha=0.1, block+randwell pooled); infeasible = m_k <= 9 ===")
mk = Mk.groupby(["min_cal", "cls"])["m_k"].mean().unstack("min_cal").round(1)
print("mean m_k per class:\n", mk.to_string())
rows = []
for mn in MIN_CAL:
    sub = Wd[(Wd.alpha == 0.1) & (Wd.method == "mond_crc_fb") & (Wd.min_cal == mn)]
    wv = sub.groupby(["scheme", "well"])[["cov", "size", "single"]].mean().groupby("scheme").mean()
    csub = Cd[(Cd.alpha == 0.1) & (Cd.method == "mond_crc_fb") & (Cd.min_cal == mn) & (Cd.n >= 20)]
    cv = csub.groupby(["scheme", "cls"])["cov"].mean().unstack("scheme")
    for s in ("block", "randwell"):
        rows.append((mn, s, wv.loc[s, "cov"], wv.loc[s, "size"], wv.loc[s, "single"],
                     (csub[csub.scheme == s]["cov"] < 0.8).mean(),
                     cv[s].get("Sandstone/Shale") if False else np.nan))
S1 = pd.DataFrame(rows, columns=["min_cal", "scheme", "cov_w", "size", "single", "share_pairs<0.8", "_"]).drop(columns="_")
print("\noverall:\n", S1.round(3).to_string(index=False))
print("\nper-class coverage (block) by MIN_N_CAL:")
tab = {}
for mn in MIN_CAL:
    csub = Cd[(Cd.alpha == 0.1) & (Cd.method == "mond_crc_fb") & (Cd.min_cal == mn) & (Cd.n >= 20) & (Cd.scheme == "block")]
    tab[mn] = csub.groupby("cls")["cov"].mean()
print(pd.DataFrame(tab).round(3).to_string())

# ---------- (1b) sensitivity to MIN_N_TEST ----------
print("\n=== SENSITIVITY to MIN_N_TEST (mond_crc_fb, alpha=0.1, MIN_N_CAL=20, block): class coverage over pairs with n>=T ===")
tab = {}
for T in (5, 20, 50, 100):
    csub = Cd[(Cd.alpha == 0.1) & (Cd.method == "mond_crc_fb") & (Cd.min_cal == 20) & (Cd.n >= T) & (Cd.scheme == "block")]
    tab[f"T>={T}"] = csub.groupby("cls")["cov"].mean()
    tab[f"pairs T>={T}"] = csub.groupby("cls").size()
print(pd.DataFrame(tab).round(3).to_string())
