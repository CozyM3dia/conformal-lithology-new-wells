"""Class-conditional (Mondrian) calibration with the well as the exchangeable unit, on saved fold scores.
Units for class k = calibration wells with >= MIN_N samples of class k. A class is 'feasible' at level alpha
only if its number of units m_k > 1/alpha - 1 (otherwise the finite-sample correction forces threshold=inf).
Methods
  lac_pooled     : one threshold, pooled samples
  crc_well       : one threshold, well unit, all classes
  mond_pooled    : per-class threshold from pooled class-k samples (global fallback if <30 samples)
  mond_crc_strict: per-class well-unit CRC; infeasible class -> always in the set (threshold inf)
  mond_crc_fb    : per-class well-unit CRC; infeasible class -> crc_well global threshold"""
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, INV_MAP, N_CLASS

MIN_N = 20
ALPHAS = (0.1, 0.05)
METHODS = ("lac_pooled", "crc_well", "mond_pooled", "mond_crc_strict", "mond_crc_fb")
files = [f for f in sorted(glob.glob(RES + r"\scores\*_*_*.npz")) if "wells_list" not in f]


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


recs = []        # (scheme, rep, fold, alpha, method, cls, well, n, cov_rate)
overall = []     # (scheme, rep, fold, alpha, method, size, single, cov_s)
mk_rows = []     # (scheme, rep, fold, cls, m_k)
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    cal_wells = np.unique(wc)
    units_all = [sc[wc == w] for w in cal_wells]
    units_k = {k: [sc[(wc == w) & (yc == k)] for w in cal_wells if ((wc == w) & (yc == k)).sum() >= MIN_N] for k in range(N_CLASS)}
    for k in range(N_CLASS):
        mk_rows.append(dict(scheme=scheme, rep=rep, fold=fold, cls=INV_MAP[k], m_k=len(units_k[k])))
    for a in ALPHAS:
        q_pool = cq(sc, a)
        q_crc = crc_units(units_all, a)
        thr = {"lac_pooled": np.full(N_CLASS, q_pool), "crc_well": np.full(N_CLASS, q_crc)}
        mp = np.full(N_CLASS, q_pool)
        ms, mf = np.full(N_CLASS, np.inf), np.full(N_CLASS, q_crc)
        for k in range(N_CLASS):
            sk = sc[yc == k]
            if len(sk) >= 30:
                mp[k] = cq(sk, a)
            qk = crc_units(units_k[k], a)
            ms[k] = qk
            if np.isfinite(qk):
                mf[k] = qk
        thr.update({"mond_pooled": mp, "mond_crc_strict": ms, "mond_crc_fb": mf})
        for meth in METHODS:
            S = Pte <= thr[meth][None, :]
            cov = S[np.arange(len(yt)), yt]
            size = S.sum(1)
            overall.append((scheme, int(rep), fold, a, meth, size.mean(), (size == 1).mean(), cov.mean()))
            for k in range(N_CLASS):
                for w in np.unique(wt[yt == k]):
                    m = (yt == k) & (wt == w)
                    if m.sum() >= MIN_N:
                        recs.append((scheme, int(rep), fold, a, meth, INV_MAP[k], int(w), int(m.sum()), cov[m].mean()))
    if (fi + 1) % 6 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

R = pd.DataFrame(recs, columns=["scheme", "rep", "fold", "alpha", "method", "cls", "well", "n", "cov"])
O = pd.DataFrame(overall, columns=["scheme", "rep", "fold", "alpha", "method", "size", "single", "cov_s"])
M = pd.DataFrame(mk_rows)
R.to_csv(RES + r"\class_wise_units.csv", index=False)
O.to_csv(RES + r"\class_wise_overall.csv", index=False)
pd.set_option("display.width", 230)

print("\n=== m_k = calibration wells containing class k (>=%d samples); mean over folds ===" % MIN_N)
mk = M.groupby("cls")["m_k"].agg(["mean", "min", "max"]).round(1)
print(mk.to_string())

for a in ALPHAS:
    print(f"\n=== alpha={a}: overall set size / singleton / sample coverage, mean over folds ===")
    g = O[O.alpha == a].groupby(["scheme", "method"])[["size", "single", "cov_s"]].mean().round(3)
    print(g.to_string())
    sub = R[R.alpha == a]
    # well-averaged class-k coverage: each (test well, class) pair counts once
    wa = sub.groupby(["cls", "scheme", "method"])["cov"].mean().unstack("method")[list(METHODS)].round(3)
    cnt = sub[sub.method == "lac_pooled"].groupby(["cls", "scheme"]).size().rename("pairs")
    wa = wa.join(cnt)
    low = sub.assign(low=sub["cov"] < 0.8).groupby(["cls", "scheme", "method"])["low"].mean().unstack("method")[list(METHODS)].round(2)
    print(f"\n--- alpha={a}: class-k coverage averaged over (test well, class) pairs; 'pairs' = number of pairs ---")
    print(wa.reset_index().sort_values(["scheme", "pairs"], ascending=[True, False]).to_string(index=False))
    print(f"\n--- alpha={a}: share of (test well, class) pairs with coverage < 0.8 ---")
    print(low.reset_index().to_string(index=False))
