"""Control for 32_: is the gain of ABC+T due to the transformer or just to averaging one more model? Compares, in the same 6 CV folds (Bayes decision):
ABC (seed 0); 0.75*ABC0 + 0.25*ABC1 (another XGBoost seed, same weight as T); 0.75*ABC0 + 0.25*T_avg; ABC0/ABC1 average; (ABC0+ABC1)/2 *0.75 + 0.25*T_avg."""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, penalty_score

A = np.load(r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\data\force2020_github\penalty_matrix.npy")
o0, o1, d = np.load(RES + r"\baseline_cv_oof.npz"), np.load(RES + r"\baseline_cv_oof_seed1.npz"), np.load(RES + r"\deep_cv_oof.npz")
assert (o0["y"] == o1["y"]).all() and (o0["y"] == d["y"]).all()
y, fold = o0["y"], o0["fold_of"]
ab = lambda o: sum(o[f"oof_{v}"].astype(np.float32) for v in "ABC") / 3
abc0, abc1, T = ab(o0), ab(o1), d["oof"].astype(np.float32).mean(0)
C = {"ABC0": abc0, "ABC1": abc1, "ABC0+ABC1 avg": (abc0 + abc1) / 2, "0.75ABC0+0.25ABC1": 0.75 * abc0 + 0.25 * abc1,
     "0.75ABC0+0.25T": 0.75 * abc0 + 0.25 * T, "0.75*avg(ABC0,1)+0.25T": 0.75 * (abc0 + abc1) / 2 + 0.25 * T}
rng = np.random.default_rng(0)
pen = {n: np.array([penalty_score(y[fold == k], (P[fold == k] @ A).argmin(1), A) for k in range(6)]) for n, P in C.items()}
for n, v in pen.items():
    print(f"{n:26s} mean {v.mean():.4f}  folds {np.round(v, 3).tolist()}")
for a, b in (("0.75ABC0+0.25T", "0.75ABC0+0.25ABC1"), ("0.75ABC0+0.25T", "ABC0"), ("0.75ABC0+0.25ABC1", "ABC0"), ("0.75*avg(ABC0,1)+0.25T", "ABC0+ABC1 avg")):
    dd = pen[a] - pen[b]
    bs = dd[rng.integers(0, 6, (4000, 6))].mean(1)
    print(f"{a} minus {b}: {dd.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] folds better {int((dd > 0).sum())}/6")
