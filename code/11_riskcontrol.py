"""RQ4: penalty-aware risk control and review budget, well as the exchangeable unit, on saved fold scores.
Selective policy: accept a sample's prediction if risk score r <= theta, otherwise send it to a reviewer
(assumed correct, cost = review).  Loss of a sample = A[y, yhat] * 1{accepted}.  Per-well loss = mean over its samples.
Conformal risk control with wells as units: choose the largest theta with
    m/(m+1) * mean_wells loss_w(theta) + B/(m+1) <= rho,   B = 4 (max penalty).
Guarantee (if wells are exchangeable): E[per-well loss of a new well] <= rho.
Policies (all use the same CRC):
  set   : r = second-largest probability (== 'conformal set is a singleton' with argmax always included); yhat = argmax
  maxp  : r = 1 - max probability; yhat = argmax
  epen  : r = min_k E[penalty of predicting k] = min_k (P @ A)_k; yhat = Bayes decision"""
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, N_CLASS

A = np.load(r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\data\force2020_github\penalty_matrix.npy")
RHOS = (0.15, 0.2, 0.3, 0.4, 0.5)
B = 4.0
files = [f for f in sorted(glob.glob(RES + r"\scores\*_*_*.npz")) if "wells_list" not in f]


def policy(P, kind):
    """P: n x K probabilities. returns (risk score r, decision yhat)."""
    if kind == "epen":
        E = P @ A
        return E.min(1), E.argmin(1)
    srt = np.sort(P, axis=1)
    am = P.argmax(1)
    if kind == "maxp":
        return 1 - srt[:, -1], am
    if kind == "set":
        return srt[:, -2], am
    raise ValueError(kind)


def crc_theta(wells_r, wells_l, rho):
    """wells_r / wells_l: lists (per cal well) of risk scores and sample losses A[y,yhat].
    returns largest theta (accept r<=theta) meeting the CRC condition; -inf if infeasible."""
    m = len(wells_r)
    if B / (m + 1) > rho:
        return -np.inf
    allr = np.concatenate(wells_r)
    grid = np.unique(np.quantile(allr, np.linspace(0, 1, 1201)))
    R = np.zeros(len(grid))
    for r, l in zip(wells_r, wells_l):
        o = np.argsort(r)
        rs, cl = r[o], np.concatenate([[0.0], np.cumsum(l[o])])
        k = np.searchsorted(rs, grid, side="left")  # strict: accept iff r < theta (right-continuous in lambda = -theta, CRC Thm 1)
        R += cl[k] / len(r)
    R /= m
    ok = np.where((m / (m + 1)) * R + B / (m + 1) <= rho)[0]
    return grid[ok[-1]] if len(ok) else -np.inf


rows = []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    base_pen = A[yt, pt.argmax(1)]
    for kind in ("set", "maxp", "epen"):
        rc, yh_c = policy(pc, kind)
        lc = A[yc, yh_c]
        rt, yh_t = policy(pt, kind)
        lt = A[yt, yh_t]
        wr = [rc[wc == w] for w in cal_wells]
        wl = [lc[wc == w] for w in cal_wells]
        for rho in RHOS:
            th = crc_theta(wr, wl, rho)
            acc = rt < th
            w_loss, w_rev, w_selrisk = [], [], []
            for w in test_wells:
                m = wt == w
                w_loss.append((lt[m] * acc[m]).mean())
                w_rev.append(1 - acc[m].mean())
                w_selrisk.append(lt[m][acc[m]].mean() if acc[m].any() else np.nan)
            rows.append(dict(scheme=scheme, rep=int(rep), fold=fold, policy=kind, rho=rho, theta=th,
                             loss_w=np.mean(w_loss), review_w=np.mean(w_rev), selrisk_w=np.nanmean(w_selrisk) if np.any(~np.isnan(w_selrisk)) else np.nan,
                             loss_s=(lt * acc).mean(), review_s=1 - acc.mean(), n_wells=len(test_wells),
                             frac_wells_over=float(np.mean(np.array(w_loss) > rho)), base_pen=float(base_pen.mean())))
    if (fi + 1) % 6 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(RES + r"\riskcontrol_rows.csv", index=False)
pd.set_option("display.width", 220)
rng = np.random.default_rng(0)


def fold_boot(v, nb=4000):
    v = np.asarray(v, float)
    idx = rng.integers(0, len(v), (nb, len(v)))
    mm = v[idx].mean(1)
    return v.mean(), np.percentile(mm, 2.5), np.percentile(mm, 97.5)


print("\nbase model (accept all): mean per-sample penalty by scheme:", R.groupby("scheme")["base_pen"].mean().round(3).to_dict())
print("\n=== per target rho: realised per-well loss (should be <= rho), review fraction; mean over 12 folds, fold-level bootstrap 95% CI ===")
out = []
for (scheme, kind, rho), d in R.groupby(["scheme", "policy", "rho"]):
    ml, lo_l, hi_l = fold_boot(d["loss_w"])
    mr, lo_r, hi_r = fold_boot(d["review_w"])
    out.append((scheme, kind, rho, len(d), ml, lo_l, hi_l, mr, lo_r, hi_r, d["frac_wells_over"].mean(), d["selrisk_w"].mean()))
O = pd.DataFrame(out, columns=["scheme", "policy", "rho", "folds", "loss_w", "loss_lo", "loss_hi", "review_w", "rev_lo", "rev_hi", "wells_loss>rho", "loss_per_accepted"])
print(O.round(3).to_string(index=False))
O.to_csv(RES + r"\riskcontrol_summary.csv", index=False)

print("\n=== review fraction by policy at each rho (block), lower is better ===")
print(O[O.scheme == "block"].pivot(index="rho", columns="policy", values="review_w").round(3).to_string())
print("\n=== review fraction by policy at each rho (randwell) ===")
print(O[O.scheme == "randwell"].pivot(index="rho", columns="policy", values="review_w").round(3).to_string())
