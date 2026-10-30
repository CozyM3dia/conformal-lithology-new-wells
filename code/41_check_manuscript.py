"""Checks the hand-typed numbers of manuscript/Naskah-Manuskrip.md against the result files. Each check recomputes the value from CSV/txt and compares it
with the literal that appears in the manuscript (rounded the way it is written). Prints PASS/FAIL per item; exit code 1 on any FAIL."""
import re
import sys
import numpy as np
import pandas as pd

R = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\results"
MS = open(r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\manuscript\Naskah-Manuskrip.md", encoding="utf8").read()
fails = []


def chk(name, got, lit, tol):
    ok = abs(got - lit) <= tol
    print(("PASS" if ok else "FAIL"), name, f"computed {got:.4f} vs manuscript {lit}")
    if not ok:
        fails.append(name)


def intext(s):
    ok = s in MS
    print(("PASS" if ok else "FAIL"), "text contains:", s[:70])
    if not ok:
        fails.append(s)


# --- 5.3 calibration wells (calib_variants_summary, alpha 0.1, block)
c = pd.read_csv(R + r"\calib_variants_summary.csv")
c = c[(c.alpha == 0.1) & (c.scheme == "block")]
g = lambda m, n, col: float(c[(c.method == m) & (c.n_cal == n)][col].iloc[0])
chk("crc m=10 size", g("crc_well", "10", "size"), 3.7, 0.05)
chk("crc m=15 size", g("crc_well", "15", "size"), 2.4, 0.05)
chk("crc m=25 size", g("crc_well", "25", "size"), 2.0, 0.05)
chk("crc all size", g("crc_well", "all", "size"), 1.9, 0.05)
chk("crc all cov", g("crc_well", "all", "cov_w"), 0.900, 0.0005)
chk("pooled m=5 cov", g("pooled", "5", "cov_w"), 0.864, 0.0005)
chk("pooled all cov", g("pooled", "all", "cov_w"), 0.873, 0.0005)
chk("pooled all size", g("pooled", "all", "size"), 1.67, 0.005)
chk("crc all single", g("crc_well", "all", "single"), 0.47, 0.005)
chk("pooled all single", g("pooled", "all", "single"), 0.56, 0.005)
chk("crc all lt80", g("crc_well", "all", "lt80"), 0.125, 0.0005)
chk("pooled all lt80", g("pooled", "all", "lt80"), 0.16, 0.005)
chk("size ratio ~13%", g("crc_well", "all", "size") / g("pooled", "all", "size") - 1, 0.13, 0.01)

# --- 5.6 risk control (rho 0.3, block)
r = pd.read_csv(R + r"\riskcontrol_summary.csv")
r = r[(r.scheme == "block") & (r.rho == 0.3)].set_index("policy")
for pol, (l, lo, hi, v, vlo, vhi) in {"epen": (0.237, 0.200, 0.273, 0.368, 0.334, 0.401), "maxp": (0.240, 0.206, 0.277, 0.365, 0.330, 0.398), "set": (0.252, 0.223, 0.282, 0.368, 0.331, 0.402)}.items():
    for col, lit in (("loss_w", l), ("loss_lo", lo), ("loss_hi", hi), ("review_w", v), ("rev_lo", vlo), ("rev_hi", vhi)):
        chk(f"risk {pol} {col}", float(r.loc[pol, col]), lit, 0.0006)
ra = pd.read_csv(R + r"\riskcontrol_summary.csv")
if (ra.loss_w <= ra.rho).all():
    print("PASS guarantee: realised penalty <= rho in all", len(ra), "cells")
else:
    print("FAIL guarantee")
    fails.append("guarantee")
print("cells:", len(ra))

# --- 5.8 families (12_families rows; block, alpha 0.1, mean of per-fold well coverage)
f = pd.read_csv(R + r"\families_rows.csv")
f = f[(f.scheme == "block") & (f.alpha == 0.1)]
for m, lo, hi in (("pooled", 0.856, 0.879), ("crc_well", 0.887, 0.902)):
    v = f[f.method == m].groupby("family").cov_w.mean()
    chk(f"families {m} min", float(v.min()), lo, 0.0006)
    chk(f"families {m} max", float(v.max()), hi, 0.0006)
sz = f[f.method == "pooled"].groupby("family")["size"].mean()
chk("xgb_sub pooled size", float(sz["xgb_sub"]), 1.59, 0.006)
chk("mlp pooled size", float(sz["mlp"]), 2.03, 0.006)

# --- 5.5 GeoLink
w = pd.read_csv(R + r"\geolink_wells.csv")
w = w[w.alpha == 0.1]
for (s, m), lit in {("block", "lac_pooled"): 0.872, ("block", "crc_well"): 0.891, ("randwell", "lac_pooled"): 0.891, ("randwell", "crc_well"): 0.908}.items() if False else []:
    pass
for s, m, lit in (("block", "lac_pooled", 0.872), ("block", "crc_well", 0.891), ("randwell", "lac_pooled", 0.891), ("randwell", "crc_well", 0.908)):
    v = w[(w.scheme == s) & (w.method == m)].groupby("well")["cov"].mean().mean()
    chk(f"geolink {s} {m}", float(v), lit, 0.0016)
k = pd.read_csv(R + r"\geolink_classes.csv")
k = k[(k.alpha == 0.1) & (k.scheme == "block")]
for cl, m, lit in (("ShalySandstone", "lac_pooled", 0.551), ("ShalySandstone", "mond_crc_fb", 0.905), ("SandyLimestone", "lac_pooled", 0.677), ("SandyLimestone", "mond_crc_fb", 0.918)):
    d = k[(k.cls == cl) & (k.method == m) & (k.n >= 20)]["cov"].mean()
    chk(f"geolink class {cl} {m}", float(d), lit, 0.0016)

# --- 5.7 GeoLink tier-1
t = pd.read_csv(R + r"\geolink_tier1_rows.csv")
for s, rule, lit_m, lit_r in (("block", "fixed0.01", 0.29, 0.08), ("randwell", "fixed0.01", 0.13, 0.03)):
    d = t[(t.scheme == s) & (t.rule == rule)]
    chk(f"gl tier1 {s} {rule} miss", float(d.miss.mean()), lit_m, 0.006)
    chk(f"gl tier1 {s} {rule} review", float(d.review.mean()), lit_r, 0.006)
for s, lit_m, lit_r in (("block", (0.0, 0.0), (0.69, 0.69)), ("randwell", (0.03, 0.03), (0.47, 0.47))):
    d = t[(t.scheme == s) & (t.rule == "fixed0.001")]
    chk(f"gl tier1 {s} 0.001 miss", float(d.miss.mean()), lit_m[0], 0.006)
    chk(f"gl tier1 {s} 0.001 review", float(d.review.mean()), lit_r[0], 0.006)
txt = open(R + r"\summary_tier1_fix.txt", encoding="utf8").read()
chk("max m_t1 (<=7)", float(re.search(r"max m_t1_5 over all folds: (\d+)", txt).group(1)), 7, 0)
chk("block epen per-well mean miss", float(re.search(r"epen_rho0.3\s+wells=8 mean miss ([\d.]+)", txt).group(1)), 0.15, 0.005)

# --- 5.1/5.2 repetitions: block<random in each rep for pooled
W = pd.read_csv(R + r"\seed_wells_fix.csv")
P = W[(W.alpha == 0.1) & (W.method == "pooled")].groupby(["scheme", "rep"])["cov"].mean().unstack("scheme")
d = (P["block"] - P["randwell"])
print("per-rep block-minus-random:", d.round(3).tolist())
chk("all reps negative (count)", float((d < 0).sum()), 5, 0)
chk("min diff (-0.005)", float(d.max()), -0.005, 0.0006)
chk("max diff (-0.038)", float(d.min()), -0.038, 0.0006)
# 2-rep random-well pooled
W2 = pd.read_csv(R + r"\seed_wells.csv")
v2 = W2[(W2.alpha == 0.1) & (W2.method == "pooled") & (W2.scheme == "randwell") & (W2.rep.isin([0, 1]))].groupby("well")["cov"].mean().mean()
chk("2-rep random pooled", float(v2), 0.887, 0.001)

intext("(mean per-well coverage 0.877 on blocked folds")
print("placeholders left:", MS.count("{{"), "| bracketed to-confirm items:", len(re.findall(r"to be confirmed|to be completed|to confirm", MS)))
print("FAILS:", fails)
sys.exit(1 if fails else 0)
