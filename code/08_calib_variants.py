"""Offline calibration variants on the saved fold scores (no refit).
 pooled   : standard split-CP quantile over pooled calibration samples
 wweight  : each calibration well gets equal total weight (1/n_samples_in_well); level inflated by (1+1/m), m = #cal wells
 crc_well : conformal risk control with the WELL as the exchangeable unit; loss = within-well miscoverage rate in [0,1]
Estimands on the test wells: sample-pooled coverage and well-averaged coverage."""
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

ALPHAS = (0.1, 0.05)
NCALS = (5, 10, 15, 25, "all")
DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
files = sorted(glob.glob(RES + r"\scores\*_*_*.npz"))
files = [f for f in files if "wells_list" not in f]
print("files:", len(files), flush=True)


def cq(s, a):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n), method="higher")


def wquant(s, w, level):
    o = np.argsort(s)
    cw = np.cumsum(w[o]) / w.sum()
    i = np.searchsorted(cw, level - 1e-12)
    return s[o][min(i, len(s) - 1)] if level < 1 else np.inf


def crc_well(s_by_well, a):
    m = len(s_by_well)
    allv = np.concatenate(s_by_well)
    grid = np.unique(np.quantile(allv, np.linspace(0, 1, 801)))
    R = np.mean([1.0 - np.searchsorted(np.sort(s), grid, side="right") / len(s) for s in s_by_well], axis=0)
    ok = np.where((m / (m + 1)) * R + 1.0 / (m + 1) <= a)[0]
    return grid[ok[0]] if len(ok) else np.inf


def evaluate(q, Pte, ste, wte, nw):
    cov = ste <= q
    size = (Pte <= q).sum(1) if np.isfinite(q) else np.full(len(ste), Pte.shape[1])
    cw = np.bincount(wte, weights=cov.astype(float), minlength=nw)
    nn = np.bincount(wte, minlength=nw)
    ok = nn > 0
    pw = cw[ok] / nn[ok]
    return dict(cov_s=cov.mean(), cov_w=pw.mean(), lt80=(pw < 0.8).mean(), size=size.mean(), single=(size == 1).mean())


rng = np.random.default_rng(0)
rows = []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    sc = 1 - pc[np.arange(len(yc)), yc]
    Pte = 1 - pt
    ste = Pte[np.arange(len(yt)), yt]
    nw = int(max(wc.max(), wt.max())) + 1
    cal_wells = np.unique(wc)
    by_well = {w: sc[wc == w] for w in cal_wells}
    for nc in NCALS:
        if nc == "all":
            m, draws = len(cal_wells), 1
        elif nc > len(cal_wells):
            continue
        else:
            m, draws = nc, DRAWS
        for d in range(draws):
            sel = cal_wells if nc == "all" else rng.choice(cal_wells, size=m, replace=False)
            s_sel = np.concatenate([by_well[w] for w in sel])
            wts = np.concatenate([np.full(len(by_well[w]), 1.0 / len(by_well[w])) for w in sel])
            for a in ALPHAS:
                qs = {"pooled": cq(s_sel, a),
                      "wweight": wquant(s_sel, wts, min(1.0, (1 - a) * (1 + 1.0 / m))),
                      "crc_well": crc_well([by_well[w] for w in sel], a)}
                for meth, q in qs.items():
                    r = evaluate(q, Pte, ste, wt, nw)
                    r.update(scheme=scheme, rep=int(rep), fold=fold, alpha=a, n_cal=str(nc), method=meth, draw=d)
                    rows.append(r)
    if (fi + 1) % 4 == 0:
        print(f"processed {fi + 1}/{len(files)}", flush=True)

R = pd.DataFrame(rows)
R.to_csv(RES + r"\calib_variants_rows.csv", index=False)
# average over draws within fold, then over folds
F = R.groupby(["scheme", "rep", "fold", "alpha", "n_cal", "method"], as_index=False)[["cov_s", "cov_w", "lt80", "size", "single"]].mean()
G = F.groupby(["alpha", "n_cal", "method", "scheme"]).agg(
    folds=("cov_w", "size"), cov_s=("cov_s", "mean"), cov_w=("cov_w", "mean"), cov_w_sd=("cov_w", "std"),
    lt80=("lt80", "mean"), size=("size", "mean"), single=("single", "mean"))
G["nominal"] = 1 - G.index.get_level_values("alpha")
G["gap_w"] = G["cov_w"] - G["nominal"]
G = G.reset_index()
G["n_cal"] = pd.Categorical(G["n_cal"], ["5", "10", "15", "25", "all"], ordered=True)
G = G.sort_values(["alpha", "scheme", "method", "n_cal"])
G.to_csv(RES + r"\calib_variants_summary.csv", index=False)
pd.set_option("display.width", 220)
for a in ALPHAS:
    print(f"\n===== alpha={a} (nominal {1 - a:.2f}); cov_w = well-averaged coverage; lt80 = share of test wells below 0.8 =====")
    print(G[G.alpha == a][["scheme", "method", "n_cal", "folds", "cov_s", "cov_w", "cov_w_sd", "gap_w", "lt80", "size", "single"]].round(3).to_string(index=False))
