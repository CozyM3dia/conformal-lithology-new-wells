"""Tier-1 escalation rule (Halite 7, Anhydrite 8, Basement 11): send a sample to review if s = P(tier-1 classes) >= tau.
Loss = fraction of tier-1 samples NOT escalated (miss rate).  Uses saved fold scores (no refit); arg 'all' adds results/scores_seeds.
Parts: (A) how many calibration wells carry tier-1 (feasibility of well-unit guarantees); (B) fixed-tau sweep, miss vs review fraction vs a
random-review baseline and vs the penalty-based review policy (11_riskcontrol, rho=0.3); (C) tau calibrated on pooled calibration tier-1 samples
(NO well-level guarantee) and (D) well-unit CRC with the unconditional loss (B = 1) to show what a formal guarantee costs."""
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, INV_MAP

A = np.load(r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\data\force2020_github\penalty_matrix.npy")
T1 = [7, 8, 11]
DIRS = [RES + r"\scores"] + ([RES + r"\scores_seeds"] if "all" in sys.argv else [])
TAUS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
DELTAS = (0.05, 0.1, 0.2)
pd.set_option("display.width", 230)
files = []
for d in DIRS:
    files += [f for f in sorted(glob.glob(d + r"\*_*_*.npz")) if "wells_list" not in f]
FIX = "fix" in sys.argv   # replace the degenerate rep-3 folds by the refits of 34_fix_rep3.py (section 25)
if FIX:
    import os
    fixed = {os.path.basename(f) for f in glob.glob(RES + r"\scores_seeds_fix\*.npz")}
    files = [f for f in files if os.path.basename(f) not in fixed] + sorted(glob.glob(RES + r"\scores_seeds_fix\*.npz"))
EXCL = "excl" in sys.argv   # drop degenerate fits (< 40 boosting rounds), see section 20
if EXCL:
    files = [f for f in files if int(np.load(f)["iters"]) >= 40]
print("files:", len(files), "dirs:", len(DIRS), flush=True)


def epen_theta(pc, yc, wc, rho=0.3, B=4.0):
    E = pc @ A
    r, yh = E.min(1), E.argmin(1)
    l = A[yc, yh]
    wells = np.unique(wc)
    m = len(wells)
    if B / (m + 1) > rho:
        return -np.inf
    grid = np.unique(np.quantile(r, np.linspace(0, 1, 1201)))
    R = np.zeros(len(grid))
    for w in wells:
        mk = wc == w
        o = np.argsort(r[mk])
        rs, cl = r[mk][o], np.concatenate([[0.0], np.cumsum(l[mk][o])])
        R += cl[np.searchsorted(rs, grid, side="left")] / mk.sum()
    R /= m
    ok = np.where((m / (m + 1)) * R + B / (m + 1) <= rho)[0]
    return grid[ok[-1]] if len(ok) else -np.inf


rows, wrows, frows = [], [], []
for fi, f in enumerate(files):
    z = np.load(f)
    scheme, rep, fold = os.path.basename(f)[:-4].split("_", 2)
    rep = int(rep)
    pc, yc, wc = z["p_cal"].astype(np.float32), z["y_cal"].astype(int), z["w_cal"].astype(int)
    pt, yt, wt = z["p_te"].astype(np.float32), z["y_te"].astype(int), z["w_te"].astype(int)
    cal_wells, test_wells = np.unique(wc), np.unique(wt)
    sc, st = pc[:, T1].sum(1), pt[:, T1].sum(1)
    t1c, t1t = np.isin(yc, T1), np.isin(yt, T1)
    m_t1 = {n: int(sum(((wc == w) & t1c).sum() >= n for w in cal_wells)) for n in (1, 5, 20)}
    base = dict(scheme=scheme, rep=rep, fold=fold)
    th_e = epen_theta(pc, yc, wc)
    Et = pt @ A
    rev_epen = ~(Et.min(1) < th_e)

    def record(name, esc):
        rows.append(dict(base, rule=name, n_t1=int(t1t.sum()), miss=int((t1t & ~esc).sum()), review=int(esc.sum()), n=len(yt),
                         **{f"miss_{INV_MAP[k]}": int(((yt == k) & ~esc).sum()) for k in T1},
                         **{f"n_{INV_MAP[k]}": int((yt == k).sum()) for k in T1}))
        for w in test_wells:
            mk = (wt == w) & t1t
            if mk.sum() >= 20:
                wrows.append(dict(base, rule=name, well=int(w), n_t1=int(mk.sum()), miss_rate=float((~esc[mk]).mean()), review=float(esc[wt == w].mean())))

    for tau in TAUS:
        record(f"fixed_tau={tau}", st >= tau)
    record("epen_rho0.3", rev_epen)
    for tau in (0.01, 0.05):
        record(f"epen_rho0.3 OR s>={tau}", rev_epen | (st >= tau))
    rng = np.random.default_rng(0)
    for q in (0.1, 0.3, 0.5):
        record(f"random_review={q}", rng.random(len(yt)) < q)
    # pooled-calibrated tau: largest tau with conformal-corrected pooled miss rate <= delta (no well-level guarantee)
    s1 = np.sort(sc[t1c])
    for dlt in DELTAS:
        n = len(s1)
        if n == 0 or dlt * (n + 1) < 1:
            tau = 0.0
        else:
            tau = s1[int(np.floor(dlt * (n + 1))) - 1]
            tau = max(tau, 0.0)
        record(f"pooledcal_delta={dlt}", st >= tau)
        frows.append(dict(base, delta=dlt, tau=float(tau), n_cal_t1=int(n), m_t1_1=m_t1[1], m_t1_5=m_t1[5], m_t1_20=m_t1[20]))
    # well-unit CRC, unconditional loss = (missed tier-1 samples)/(samples in well), B = 1
    m = len(cal_wells)
    grid = np.unique(np.concatenate([[0.0], np.quantile(sc[t1c], np.linspace(0, 1, 401)) if t1c.any() else [0.0]]))
    Rw = np.zeros(len(grid))
    for w in cal_wells:
        mk = wc == w
        v = sc[mk & t1c]
        Rw += (np.searchsorted(np.sort(v), grid, side="left") / mk.sum())
    Rw /= m
    for rho in (0.005, 0.01, 0.03, 0.05):
        ok = np.where((m / (m + 1)) * Rw + 1.0 / (m + 1) <= rho)[0]
        tau = grid[ok[-1]] if len(ok) else 0.0
        record(f"crc_unconditional_rho={rho}", st >= tau)
        frows.append(dict(base, delta=f"crc_rho={rho}", tau=float(tau), n_cal_t1=int(t1c.sum()), m_t1_1=m_t1[1], m_t1_5=m_t1[5], m_t1_20=m_t1[20],
                          feasible=bool(len(ok))))

R = pd.DataFrame(rows)
Wr = pd.DataFrame(wrows)
F = pd.DataFrame(frows)
R.to_csv(RES + r"\tier1_rows" + ("_fix" if FIX else "") + ".csv", index=False)
Wr.to_csv(RES + r"\tier1_wells" + ("_fix" if FIX else "") + ".csv", index=False)

print("\n=== (A) calibration wells carrying tier-1 (m_t1 at >=1/5/20 samples) and test tier-1 samples, per fold (rep 0) ===")
a0 = F[(F.rep == 0) & (F.delta == 0.1)][["scheme", "fold", "n_cal_t1", "m_t1_1", "m_t1_5", "m_t1_20"]]
t0 = R[(R.rep == 0) & (R.rule == "fixed_tau=0.1")][["scheme", "fold", "n_t1"]]
print(a0.merge(t0, on=["scheme", "fold"]).to_string(index=False))
print("share of block folds (all reps) with m_t1_5 >= 10:", float((F[(F.scheme == 'block') & (F.delta == 0.1)].m_t1_5 >= 10).mean()),
      "; max m_t1_5 over all folds:", int(F.m_t1_5.max()))

rng = np.random.default_rng(1)


def boot_fold(g, nb=3000):
    """g: rows (one per fold-rep) with miss, n_t1, review, n -> pooled miss rate and review fraction; resample folds."""
    idx = rng.integers(0, len(g), (nb, len(g)))
    mi, nt, rv, nn = g.miss.values, g.n_t1.values, g.review.values, g.n.values
    ms = mi[idx].sum(1) / np.maximum(nt[idx].sum(1), 1)
    rs = rv[idx].sum(1) / nn[idx].sum(1)
    return (mi.sum() / max(nt.sum(), 1), *np.percentile(ms, [2.5, 97.5]), rv.sum() / nn.sum(), *np.percentile(rs, [2.5, 97.5]))


print("\n=== (B,C,D) tier-1 miss rate (pooled over test tier-1 samples; folds with tier-1 only) and review fraction (all samples), 95% CI fold bootstrap ===")
for scheme in ("block", "randwell"):
    print(f"\n--- {scheme} ---")
    out = []
    for rule, g in R[R.scheme == scheme].groupby("rule", sort=False):
        g = g[g.n_t1 > 0]
        mm, ml, mh, rr, rl, rh = boot_fold(g)
        out.append((rule, len(g), int(g.n_t1.sum()), mm, ml, mh, rr, rl, rh))
    print(pd.DataFrame(out, columns=["rule", "folds_with_t1", "n_t1", "miss", "miss_lo", "miss_hi", "review", "rev_lo", "rev_hi"]).round(3).to_string(index=False))

print("\n=== per-class miss rate, block, pooled over test samples ===")
for rule in ("fixed_tau=0.02", "fixed_tau=0.05", "fixed_tau=0.1", "epen_rho0.3", "pooledcal_delta=0.1", "pooledcal_delta=0.2"):
    g = R[(R.scheme == "block") & (R.rule == rule)]
    print(rule, {INV_MAP[k]: (round(g[f"miss_{INV_MAP[k]}"].sum() / max(g[f"n_{INV_MAP[k]}"].sum(), 1), 3), int(g[f"n_{INV_MAP[k]}"].sum())) for k in T1})

print("\n=== per-(test well, tier-1 present >=20 samples) miss rate; share of wells with miss rate > 0.2, block ===")
for rule in ("fixed_tau=0.02", "fixed_tau=0.05", "fixed_tau=0.1", "epen_rho0.3", "pooledcal_delta=0.1", "pooledcal_delta=0.2"):
    g = Wr[(Wr.scheme == "block") & (Wr.rule == rule)]
    wm = g.groupby("well")["miss_rate"].mean()
    print(f"{rule:24s} wells={len(wm)} mean miss {wm.mean():.3f}  share>0.2: {(wm > 0.2).mean():.2f}  share>0.5: {(wm > 0.5).mean():.2f}")

print("\n=== calibrated tau and miss on test, per block fold (rep 0, delta=0.1) ===")
x = F[(F.rep == 0) & (F.scheme == "block") & (F.delta == 0.1)][["fold", "tau", "n_cal_t1", "m_t1_5"]]
y = R[(R.rep == 0) & (R.scheme == "block") & (R.rule == "pooledcal_delta=0.1")][["fold", "n_t1", "miss", "review", "n"]]
y = y.assign(miss_rate=y.miss / y.n_t1.clip(lower=1), review_frac=y.review / y.n)
print(x.merge(y, on="fold").round(3).to_string(index=False))

print("\n=== CRC unconditional (B=1): feasibility; tau=0 means 'review nothing is already within bound' (tau>0 => review something) ===")
c = F[F.delta.astype(str).str.startswith("crc")]
print(c.groupby(["scheme", "delta"]).agg(tau_mean=("tau", "mean"), feasible=("feasible", "mean")).round(4).to_string())

print("\n=== per-fold miss rate / review fraction (block, rep 0), tier-1 test samples per fold ===")
for rule in ("fixed_tau=0.01", "epen_rho0.3", "epen_rho0.3 OR s>=0.01"):
    g = R[(R.scheme == "block") & (R.rule == rule) & (R.rep == 0)]
    print(rule, {r.fold: (int(r.n_t1), round(r.miss / max(r.n_t1, 1), 3), round(r.review / r.n, 3)) for r in g.itertuples()})
