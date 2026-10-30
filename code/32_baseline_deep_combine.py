"""Does adding a transformer to the A+B+C ensemble lower the penalty in well-level CV (108 wells, 6 folds)? Uses the OOF files of 30_ and 31_.
Per fold: penalty (argmax and Bayes decision) for ABC, transformer alone (each seed and seed-average), and ABC+T with weights w in {1/4 (equal member), 0.5}.
No weight is tuned on the data beyond reporting both; hidden wells are not used."""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import RES, penalty_score

A = np.load(r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\data\force2020_github\penalty_matrix.npy")
o = np.load(RES + r"\baseline_cv_oof.npz")
d = np.load(RES + r"\deep_cv_oof.npz")
assert (o["y"] == d["y"]).all() and (o["wells"] == d["wells"]).all()
y, fold = o["y"], o["fold_of"]
abc = (o["oof_A"].astype(np.float32) + o["oof_B"].astype(np.float32) + o["oof_C"].astype(np.float32)) / 3
T = d["oof"].astype(np.float32)
Tm = T.mean(0)
cands = {"ABC": abc, "T_seed0": T[0], "T_avg": Tm}
if len(T) > 1:
    cands["T_seed1"] = T[1]
for w in (0.25, 0.5):
    cands[f"ABC+T_avg w={w}"] = (1 - w) * abc + w * Tm
    cands[f"ABC+T_seed0 w={w}"] = (1 - w) * abc + w * T[0]
rows = []
for name, P in cands.items():
    for rule, f in (("argmax", lambda P: P.argmax(1)), ("bayes", lambda P: (P @ A).argmin(1))):
        pred = f(P)
        for k in range(6):
            m = fold == k
            rows.append(dict(model=name, rule=rule, fold=k, pen=penalty_score(y[m], pred[m], A)))
        rows.append(dict(model=name, rule=rule, fold=-1, pen=penalty_score(y, pred, A)))
R = pd.DataFrame(rows)
R.to_csv(RES + r"\baseline_deep_combine.csv", index=False)
pd.set_option("display.width", 200)
F = R[R.fold >= 0]
print("=== mean penalty over 6 folds (sd), pooled over rows ===")
S = F.groupby(["model", "rule"])["pen"].agg(["mean", "std"]).round(4).join(R[R.fold == -1].set_index(["model", "rule"])["pen"].rename("pooled").round(4))
print(S.to_string())
rng = np.random.default_rng(0)
print("\n=== paired fold differences vs ABC (same rule); bootstrap over 6 folds is crude, so also the count of folds improved ===")
for rule in ("argmax", "bayes"):
    base = F[(F.model == "ABC") & (F.rule == rule)].set_index("fold").pen
    for name in cands:
        if name == "ABC":
            continue
        dd = F[(F.model == name) & (F.rule == rule)].set_index("fold").pen - base
        bs = dd.values[rng.integers(0, 6, (4000, 6))].mean(1)
        print(f"{rule:6s} {name:20s} mean {dd.mean():+.4f}  folds better {int((dd > 0).sum())}/6  range [{dd.min():+.3f}, {dd.max():+.3f}]  boot CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
print("\nper-fold ABC (bayes):", F[(F.model == "ABC") & (F.rule == "bayes")].pen.round(3).tolist())
print("per-fold T_avg (bayes):", F[(F.model == "T_avg") & (F.rule == "bayes")].pen.round(3).tolist())
