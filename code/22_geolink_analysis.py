"""Analysis of the GeoLink fold scores: calibration variants vs number of calibration wells, class-wise (Mondrian + well unit),
two-stage bootstrap.  Same estimands as 08/09/10/13 on FORCE: cov_w = coverage averaged over test wells."""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

D = RES + r"\scores_geolink"
meta = json.load(open(D + r"\meta.json"))
NAMES = meta["names"]
files = sorted(glob.glob(D + r"\*_*_*.npz"))
MIN_N = 20
ALPHAS = (0.1, 0.05)
NCALS = (5, 10, 15, 25, 50, "all")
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


def evaluate(thr, Pte, yt, wt, test_wells):
    S = Pte <= thr[None, :]
    cov = S[np.arange(len(yt)), yt]
    size = S.sum(1)
    pw = np.array([cov[wt == w].mean() for w in test_wells])
    return cov, size, pw


V, W, C, MK = [], [], [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    rep = int(rep)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    K = pc.shape[1]
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    by_well = {w: sc[wc == w] for w in cal_wells}
    # (1) calibration variants vs number of calibration wells
    for nc in NCALS:
        if nc != "all" and nc > len(cal_wells):
            continue
        draws = 1 if nc == "all" else 10
        for d in range(draws):
            sel = cal_wells if nc == "all" else rng.choice(cal_wells, nc, replace=False)
            s_sel = np.concatenate([by_well[w] for w in sel])
            units = [by_well[w] for w in sel]
            for a in ALPHAS:
                for meth, q in (("pooled", cq(s_sel, a)), ("crc_well", crc_units(units, a))):
                    cov, size, pw = evaluate(np.full(K, q), Pte, yt, wt, test_wells)
                    V.append((scheme, rep, fold, a, str(nc), meth, d, pw.mean(), size.mean(), (size == 1).mean(), (pw < 0.8).mean()))
    # (2) class-wise at n_cal = all
    units_all = [by_well[w] for w in cal_wells]
    units_k = {k: [sc[(wc == w) & (yc == k)] for w in cal_wells if ((wc == w) & (yc == k)).sum() >= MIN_N] for k in range(K)}
    for k in range(K):
        MK.append((scheme, rep, fold, NAMES[k], len(units_k[k])))
    for a in ALPHAS:
        q_pool, q_crc = cq(sc, a), crc_units(units_all, a)
        mp, mf = np.full(K, q_pool), np.full(K, q_crc)
        for k in range(K):
            sk = sc[yc == k]
            if len(sk) >= 30:
                mp[k] = cq(sk, a)
            qk = crc_units(units_k[k], a)
            if np.isfinite(qk):
                mf[k] = qk
        for meth, thr in (("lac_pooled", np.full(K, q_pool)), ("crc_well", np.full(K, q_crc)), ("mond_pooled", mp), ("mond_crc_fb", mf)):
            cov, size, pw = evaluate(thr, Pte, yt, wt, test_wells)
            for i, w in enumerate(test_wells):
                W.append((scheme, rep, fold, a, meth, int(w), pw[i], size[wt == w].mean()))
                for k in range(K):
                    m = (wt == w) & (yt == k)
                    if m.sum() >= MIN_N:
                        C.append((scheme, rep, fold, a, meth, int(w), NAMES[k], int(m.sum()), cov[m].mean()))
    if (fi + 1) % 8 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

Vd = pd.DataFrame(V, columns=["scheme", "rep", "fold", "alpha", "n_cal", "method", "draw", "cov_w", "size", "single", "lt80"])
Wd = pd.DataFrame(W, columns=["scheme", "rep", "fold", "alpha", "method", "well", "cov", "size"])
Cd = pd.DataFrame(C, columns=["scheme", "rep", "fold", "alpha", "method", "well", "cls", "n", "cov"])
Mk = pd.DataFrame(MK, columns=["scheme", "rep", "fold", "cls", "m_k"])
Vd.to_csv(RES + r"\geolink_variants.csv", index=False)
Wd.to_csv(RES + r"\geolink_wells.csv", index=False)
Cd.to_csv(RES + r"\geolink_classes.csv", index=False)

print(f"\nfiles: {len(files)}; classes: {len(NAMES)}")
print("\n=== (1) coverage per test well vs number of calibration wells (mean over folds x reps) ===")
F = Vd.groupby(["scheme", "rep", "fold", "alpha", "n_cal", "method"], as_index=False)[["cov_w", "size", "single", "lt80"]].mean()
for a in ALPHAS:
    G = F[F.alpha == a].groupby(["scheme", "method", "n_cal"])[["cov_w", "size", "single", "lt80"]].mean().reset_index()
    G["n_cal"] = pd.Categorical(G["n_cal"], [str(x) for x in NCALS], ordered=True)
    G = G.sort_values(["scheme", "method", "n_cal"])
    G["gap"] = G.cov_w - (1 - a)
    print(f"\n-- alpha={a} (nominal {1 - a:.2f}) --")
    print(G.round(3).to_string(index=False))


def boot(v, nb=4000):
    v = np.asarray(v, float)
    i = rng.integers(0, len(v), (nb, len(v)))
    m = v[i].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def two_stage(df, nb=3000):
    cl = [g["cov"].values for _, g in df.groupby(["rep", "fold"])]
    out = np.empty(nb)
    for b in range(nb):
        pick = rng.integers(0, len(cl), len(cl))
        out[b] = np.concatenate([rng.choice(cl[i], len(cl[i])) for i in pick]).mean()
    return out


print("\n=== (3) well-averaged coverage with two-stage bootstrap (fold x rep, then wells), n_cal = all ===")
rows = []
draws = {}
for (a, meth, s), d in Wd.groupby(["alpha", "method", "scheme"]):
    per = d.groupby(["rep", "fold", "well"])["cov"].mean().reset_index()
    out = two_stage(per)
    draws[(a, meth, s)] = out
    rows.append((a, meth, s, per["cov"].mean(), np.percentile(out, 2.5), np.percentile(out, 97.5), d["size"].mean()))
print(pd.DataFrame(rows, columns=["alpha", "method", "scheme", "cov_w", "lo", "hi", "size"]).round(3).to_string(index=False))
print("\nblock - randwell (two-stage, unpaired):")
for a in ALPHAS:
    for meth in ("lac_pooled", "crc_well", "mond_pooled", "mond_crc_fb"):
        db = draws[(a, meth, "block")] - rng.permutation(draws[(a, meth, "randwell")])
        mb = Wd[(Wd.alpha == a) & (Wd.method == meth) & (Wd.scheme == "block")]["cov"].mean() - Wd[(Wd.alpha == a) & (Wd.method == meth) & (Wd.scheme == "randwell")]["cov"].mean()
        print(f"alpha={a} {meth:12s} diff={mb:+.3f}  CI [{np.percentile(db, 2.5):+.3f}, {np.percentile(db, 97.5):+.3f}]")

print("\n=== (2) per class, alpha=0.1: coverage averaged over (test well, class) pairs with >=%d samples; m_k = calibration wells containing class ===" % MIN_N)
sub = Cd[Cd.alpha == 0.1]
tab = sub.groupby(["scheme", "cls", "method"])["cov"].mean().unstack("method")[["lac_pooled", "crc_well", "mond_pooled", "mond_crc_fb"]]
tab["pairs"] = sub[sub.method == "lac_pooled"].groupby(["scheme", "cls"]).size()
tab = tab.join(Mk.groupby(["scheme", "cls"])["m_k"].mean().rename("m_k"))
for s in ("block", "randwell"):
    print(f"\n-- {s} --")
    print(tab.loc[s].sort_values("pairs", ascending=False).round(3).to_string())
print("\nshare of (well,class) pairs with coverage < 0.8 (block, alpha=0.1):")
print(sub[sub.scheme == "block"].assign(low=lambda d: d["cov"] < 0.8).groupby(["cls", "method"])["low"].mean().unstack("method").round(2).to_string())
