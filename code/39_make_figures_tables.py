"""Figures and tables for the manuscript, generated only from saved result CSVs (no manual numbers). Outputs: figures/*.png, tables/*.md, tables/numbers.json.
Well-level bootstrap: every test well averaged over the 5 repetitions (rep 3 uses the refit folds of 34_fix_rep3.py; folds r5 of rep 3 remains the degenerate original)."""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

ROOT = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3"
FIG, TAB = ROOT + r"\figures", ROOT + r"\tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
rng = np.random.default_rng(0)
B = 3000
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"pooled": "#c0392b", "crc_well": "#1f77b4", "mond_pooled": "#e59866", "mond_crc_fb": "#2e86c1"}
LAB = {"pooled": "Standard (pooled)", "crc_well": "Well-unit CRC", "mond_pooled": "Mondrian, pooled", "mond_crc_fb": "Mondrian, well-unit"}
CLS = {65030: "Sandstone/Shale", 80000: "Marl", 90000: "Coal", 99000: "Tuff"}
num = {}

# ---------- Table 2 / Figure 1: well-averaged coverage with well-level bootstrap CI
W = pd.read_csv(RES + r"\seed_wells_fix.csv")
wide = W.groupby(["alpha", "scheme", "method", "well"])["cov"].mean().unstack("well")
idx = rng.integers(0, wide.shape[1], size=(B, wide.shape[1]))
boot, est = {}, {}
for key, row in wide.iterrows():
    v = row.values
    boot[key] = v[idx].mean(1)
    est[key] = (v.mean(), *np.percentile(boot[key], [2.5, 97.5]))
rows = []
for a in (0.1, 0.05):
    for m in ("pooled", "crc_well", "mond_pooled", "mond_crc_fb"):
        r = {"alpha": a, "method": LAB[m]}
        for s in ("block", "randwell"):
            e = est[(a, s, m)]
            r[s] = f"{e[0]:.3f} [{e[1]:.3f}, {e[2]:.3f}]"
        d = boot[(a, "block", m)] - boot[(a, "randwell", m)]
        r["block-minus-random"] = f"{est[(a, 'block', m)][0] - est[(a, 'randwell', m)][0]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
        rows.append(r)
        num[f"cov_{a}_{m}_block"], num[f"cov_{a}_{m}_randwell"] = est[(a, "block", m)][0], est[(a, "randwell", m)][0]
T2 = pd.DataFrame(rows)
open(TAB + r"\table2_coverage.md", "w", encoding="utf8").write(T2.to_markdown(index=False))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, m in enumerate(("pooled", "crc_well", "mond_pooled", "mond_crc_fb")):
    for j, s in enumerate(("block", "randwell")):
        e = est[(0.1, s, m)]
        x = i + (j - 0.5) * 0.3
        ax.errorbar(x, e[0], yerr=[[e[0] - e[1]], [e[2] - e[0]]], fmt="o" if s == "block" else "s", color=COL[m], capsize=3, mfc=COL[m] if s == "block" else "white")
ax.axhline(0.9, color="k", ls="--", lw=0.8)
ax.set_xticks(range(4))
ax.set_xticklabels([LAB[m].replace(", ", ",\n") for m in ("pooled", "crc_well", "mond_pooled", "mond_crc_fb")])
ax.set_ylabel("Coverage per test well (mean)")
ax.set_title("FORCE 2020, target 0.90; filled = leave-quadrant-out, open = random wells", fontsize=8)
fig.tight_layout()
fig.savefig(FIG + r"\fig1_coverage.png")
plt.close(fig)

# ---------- Table 3: per-repetition coverage (block and random)
P = W[W.alpha == 0.1].groupby(["scheme", "method", "rep"])["cov"].mean().unstack("rep")
rows = []
for s in ("block", "randwell"):
    for m in ("pooled", "crc_well"):
        rows.append({"scheme": s, "method": LAB[m], **{f"rep {r}": f"{P.loc[(s, m), r]:.3f}" for r in P.columns}, "sd": f"{P.loc[(s, m)].std(ddof=1):.3f}"})
        num[f"rep_sd_{s}_{m}"] = P.loc[(s, m)].std(ddof=1)
pd.DataFrame(rows).to_markdown(TAB + r"\table3_reps.md", index=False)

# ---------- Table 4 / Figure 2: key-class coverage (block, alpha 0.1)
C = pd.read_csv(RES + r"\seed_classes_fix.csv")
C = C[(C.alpha == 0.1) & (C.scheme == "block")]
g = C.groupby(["cls", "method", "well"])["cov"].mean().reset_index()
rows = []
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for i, k in enumerate(CLS):
    r = {"class": f"{CLS[k]} ({k})"}
    for m in ("pooled", "crc_well", "mond_pooled", "mond_crc_fb"):
        v = g[(g.cls == k) & (g.method == m)]["cov"].values
        bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
        r[LAB[m]] = f"{v.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        r["wells"] = len(v)
        num[f"cls_{k}_{m}"] = v.mean()
        if m in ("pooled", "mond_crc_fb"):
            ax.bar(i + (0.2 if m == "mond_crc_fb" else -0.2), v.mean(), 0.38, color=COL[m], label=LAB[m] if i == 0 else None)
    rows.append(r)
ax.axhline(0.9, color="k", ls="--", lw=0.8)
ax.set_xticks(range(len(CLS)))
ax.set_xticklabels(list(CLS.values()))
ax.set_ylabel("Coverage of class, per test well")
ax.set_ylim(0, 1.15)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
fig.tight_layout()
fig.savefig(FIG + r"\fig2_classwise.png")
plt.close(fig)
pd.DataFrame(rows).to_markdown(TAB + r"\table4_classwise.md", index=False)

# ---------- Figure 3: coverage and set size vs number of calibration wells (FORCE, block)
cv = pd.read_csv(RES + r"\calib_variants_summary.csv")
cv = cv[(cv.alpha == 0.1) & (cv.scheme == "block") & (cv.method.isin(["pooled", "crc_well"]))].copy()
cv["n"] = cv.n_cal.replace({"all": "35"}).astype(int)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
for m in ("pooled", "crc_well"):
    d = cv[cv.method == m].sort_values("n")
    axs[0].plot(d.n, d.cov_w, "o-", color=COL[m], label=LAB[m])
    axs[1].plot(d.n, d["size"], "o-", color=COL[m])
axs[0].axhline(0.9, color="k", ls="--", lw=0.8)
axs[0].axvline(9, color="gray", ls=":", lw=0.8)
axs[0].set_xlabel("Calibration wells")
axs[0].set_ylabel("Coverage per well")
axs[0].legend(frameon=False, fontsize=7)
axs[1].set_xlabel("Calibration wells")
axs[1].set_ylabel("Mean set size")
axs[1].set_yscale("log")
fig.tight_layout()
fig.savefig(FIG + r"\fig3_calibration_wells.png")
plt.close(fig)
num["n_cal_all_note"] = "all = 34-36 calibration wells per block fold (mean about 35)"

# ---------- Table 5: tier-1 escalation, FORCE and GeoLink
t = pd.read_csv(RES + r"\tier1_rows_fix.csv")
rows = []
for s in ("block", "randwell"):
    d0 = t[t.scheme == s]
    for rule in ("fixed_tau=0.01", "fixed_tau=0.005", "pooledcal_delta=0.1", "epen_rho0.3", "epen_rho0.3 OR s>=0.01", "random_review=0.3"):
        d = d0[(d0.rule == rule) & (d0.n_t1 > 0)]
        miss, rev = d.miss.sum() / d.n_t1.sum(), d.review.sum() / d.n.sum()
        rows.append({"scheme": s, "rule": rule, "folds": len(d), "tier-1 samples": int(d.n_t1.sum()), "miss rate": f"{miss:.3f}", "review fraction": f"{rev:.3f}"})
        num[f"t1_{s}_{rule}_miss"], num[f"t1_{s}_{rule}_rev"] = miss, rev
pd.DataFrame(rows).to_markdown(TAB + r"\table5_tier1_force.md", index=False)
g1 = pd.read_csv(RES + r"\geolink_tier1_rows.csv")
rows = []
for s in ("block", "randwell"):
    for rule in ("fixed0.001", "fixed0.01", "cal0.1"):
        d = g1[(g1.scheme == s) & (g1.rule == rule)]
        rows.append({"scheme": s, "rule": rule, "folds": len(d), "mean miss": f"{d.miss.mean():.3f}", "max miss": f"{d.miss.max():.3f}", "mean review": f"{d.review.mean():.3f}"})
        num[f"gl_t1_{s}_{rule}_miss"] = d.miss.mean()
pd.DataFrame(rows).to_markdown(TAB + r"\table6_tier1_geolink.md", index=False)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for s, mk in (("block", "o"), ("randwell", "s")):
    d0 = t[t.scheme == s]
    for rule, col, lab in (("fixed_tau=0.005", "#c0392b", "probability threshold"), ("epen_rho0.3", "#1f77b4", "penalty-based policy"), ("epen_rho0.3 OR s>=0.01", "#27ae60", "penalty OR threshold 0.01")):
        d = d0[(d0.rule == rule) & (d0.n_t1 > 0)]
        ax.scatter(d.review.sum() / d.n.sum(), d.miss.sum() / d.n_t1.sum(), marker=mk, color=col, label=lab if s == "block" else None, s=40)
xs = np.linspace(0, 1, 50)
ax.plot(xs, 1 - xs, "k--", lw=0.8, label="random review")
ax.set_xlabel("Fraction of samples reviewed")
ax.set_ylabel("Tier-1 samples missed")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG + r"\fig4_tier1.png")
plt.close(fig)

# ---------- Table 7: transformer in the CV ensemble
bd = pd.read_csv(RES + r"\baseline_deep_combine.csv")
json.dump({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in num.items()}, open(TAB + r"\numbers.json", "w"), indent=1)
print("done", len(num), "numbers")
print(T2.to_string(index=False))
