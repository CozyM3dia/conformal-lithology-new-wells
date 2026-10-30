import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES

tag = sys.argv[1] if len(sys.argv) > 1 else "V3"
rows = pd.read_csv(RES + rf"\block_cp_rows_{tag}.csv")
pc = pd.read_csv(RES + rf"\block_cp_perclass_{tag}.csv")
pw = pd.read_csv(RES + rf"\block_cp_perwell_{tag}.csv")
rng = np.random.default_rng(0)
pd.set_option("display.width", 200)

print("=== fold-level coverage (mean over folds x reps), size, singleton, penalty ===")
g = rows.groupby(["alpha", "method", "scheme"]).agg(
    folds=("cov", "size"), cov_mean=("cov", "mean"), cov_sd=("cov", "std"), cov_min=("cov", "min"),
    size=("size", "mean"), single=("single", "mean"), empty=("empty", "mean"), penalty=("penalty", "mean"))
g["nominal"] = 1 - g.index.get_level_values("alpha")
g["gap"] = g["cov_mean"] - g["nominal"]
print(g.round(3).to_string())

print("\n=== block minus randwell (fold means), bootstrap 95% CI ===")
for (a, m), d in rows.groupby(["alpha", "method"]):
    b = d[d.scheme == "block"]["cov"].values
    r = d[d.scheme == "randwell"]["cov"].values
    diffs = [rng.choice(b, len(b)).mean() - rng.choice(r, len(r)).mean() for _ in range(5000)]
    print(f"alpha={a} {m:8s} diff={b.mean() - r.mean():+.3f}  CI=[{np.percentile(diffs, 2.5):+.3f},{np.percentile(diffs, 97.5):+.3f}]")

print("\n=== per-fold block (rep-mean) LAC alpha=0.1 ===")
x = rows[(rows.alpha == 0.1) & (rows.method == "LAC") & (rows.scheme == "block")].groupby("fold")[["cov", "size", "penalty", "n_wells"]].mean()
print(x.round(3).to_string())

print("\n=== per-class coverage, alpha=0.1, pooled by n ===")
pc["covn"] = pc["cov"] * pc["n"]
t = pc[pc.alpha == 0.1].groupby(["cls", "method", "scheme"]).agg(n=("n", "sum"), covn=("covn", "sum"))
t["cov"] = t["covn"] / t["n"]
tt = t["cov"].unstack(["method", "scheme"]).round(3)
tt.insert(0, "n_block", t.xs(("LAC", "block"), level=("method", "scheme"))["n"].astype(int))
print(tt.sort_values("n_block", ascending=False).to_string())

print("\n=== per-well coverage, alpha=0.1 ===")
for (m, s), d in pw[pw.alpha == 0.1].groupby(["method", "scheme"]):
    c = d["cov"].values
    print(f"{m:8s} {s:8s} wells-evals={len(c)} p5={np.percentile(c, 5):.2f} p10={np.percentile(c, 10):.2f} p25={np.percentile(c, 25):.2f} "
          f"med={np.median(c):.2f}  frac<0.8={np.mean(c < 0.8):.2f}  frac<0.5={np.mean(c < 0.5):.2f}")
