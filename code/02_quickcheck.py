import sys
import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

A = np.load(DATA + r"\force2020_github\penalty_matrix.npy")
rng = np.random.default_rng(0)

for tag in ["noctx", "ctx"]:
    z = np.load(RES + rf"\baseline_xgb_{tag}.npz", allow_pickle=True)
    print(f"\n===== {tag} =====")
    # 1) expected-penalty (Bayes) decision vs argmax
    for name in ["val", "open", "hidden"]:
        p, y = z[f"p_{name}"], z[f"y_{name}"]
        am = p.argmax(1)
        bayes = (p @ A).argmin(1)  # E[A[y, k]] = sum_y p(y) A[y, k]
        print(f"{name:7s} argmax={penalty_score(y, am, A):.4f}  expected-penalty={penalty_score(y, bayes, A):.4f}  "
              f"macroF1 {f1_score(y, am, average='macro'):.3f}->{f1_score(y, bayes, average='macro'):.3f}")

    # 2) split-CP (LAC) coverage preview. calibrate on 10 held-out train wells ('val'), test elsewhere
    pc, yc = z["p_val"], z["y_val"]
    sc = 1 - pc[np.arange(len(yc)), yc]
    for alpha in (0.1, 0.05):
        n = len(sc)
        q = np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        print(f"\nalpha={alpha}  nominal={1 - alpha:.2f}  q_hat={q:.3f}")
        for name in ["open", "hidden"]:
            p, y, w = z[f"p_{name}"], z[f"y_{name}"], z[f"well_{name}"]
            S = (1 - p) <= q
            cov = S[np.arange(len(y)), y]
            size = S.sum(1)
            wells = np.unique(w)
            per_well = np.array([cov[w == k].mean() for k in wells])
            print(f"  {name:7s} marginal cov={cov.mean():.3f}  mean|set|={size.mean():.2f}  singleton={np.mean(size == 1):.2f}  "
                  f"empty={np.mean(size == 0):.3f} | per-well cov min={per_well.min():.2f} p25={np.percentile(per_well, 25):.2f} med={np.median(per_well):.2f} max={per_well.max():.2f}")
            # per-class coverage (classes with >=200 samples)
            cl = [(k, int((y == k).sum()), cov[y == k].mean()) for k in range(12) if (y == k).sum() >= 200]
            print("          per-class cov:", "  ".join(f"{INV_MAP[k]}:{c:.2f}(n={n})" for k, n, c in cl))

        # naive random-sample split inside 'open' (same wells in calib and test) = wrong protocol
        p, y = z["p_open"], z["y_open"]
        idx = rng.permutation(len(y)); h = len(y) // 2
        c_i, t_i = idx[:h], idx[h:]
        s2 = 1 - p[c_i, y[c_i]]
        q2 = np.quantile(s2, min(1.0, np.ceil((len(s2) + 1) * (1 - alpha)) / len(s2)), method="higher")
        S2 = (1 - p[t_i]) <= q2
        print(f"  random-sample split inside open: cov={S2[np.arange(len(t_i)), y[t_i]].mean():.3f}  mean|set|={S2.sum(1).mean():.2f}")
