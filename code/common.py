import numpy as np
import pandas as pd

ROOT = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3"
DATA = ROOT + r"\data"
RES = ROOT + r"\results"

LABEL = "FORCE_2020_LITHOFACIES_LITHOLOGY"
LITHO_MAP = {30000: 0, 65030: 1, 65000: 2, 80000: 3, 74000: 4, 70000: 5,
             70032: 6, 88000: 7, 86000: 8, 99000: 9, 90000: 10, 93000: 11}
INV_MAP = {v: k for k, v in LITHO_MAP.items()}
N_CLASS = 12

LOGS = ["CALI", "RSHA", "RMED", "RDEP", "RHOB", "GR", "SGR", "NPHI", "PEF", "DTC",
        "SP", "BS", "ROP", "DTS", "DCAL", "DRHO", "MUDWEIGHT", "RMIC", "ROPA", "RXO"]
RESIST = ["RSHA", "RMED", "RDEP", "RMIC", "RXO"]
CTX_LOGS = ["GR", "RHOB", "NPHI", "DTC", "RDEP", "PEF"]


def load_all():
    tr = pd.read_csv(DATA + r"\force2020_extracted\train.csv", sep=";")
    lb_x = pd.read_csv(DATA + r"\force2020_github\leaderboard_test_features.csv", sep=";")
    lb_y = pd.read_csv(DATA + r"\force2020_github\leaderboard_test_target.csv", sep=";")
    hd = pd.read_csv(DATA + r"\force2020_github\hidden_test.csv", sep=";")
    lb = lb_x.merge(lb_y, on=["WELL", "DEPTH_MD"], how="left", validate="one_to_one")
    A = np.load(DATA + r"\force2020_github\penalty_matrix.npy")
    return tr, lb, hd, A


def encode_labels(df):
    return df[LABEL].map(LITHO_MAP).astype(int).values


def penalty_score(y_true, y_pred, A):
    """FORCE 2020 score: negative mean penalty, higher (closer to 0) is better."""
    return -float(A[y_true.astype(int), y_pred.astype(int)].mean())


def build_features(df, cat_maps, context=True, wellnorm=False):
    df = df.sort_values(["WELL", "DEPTH_MD"], kind="stable").reset_index(drop=True)
    X = pd.DataFrame(index=df.index)
    for c in LOGS:
        v = df[c].astype("float32")
        if c in RESIST:
            v = np.log10(v.clip(lower=1e-3))
        X[c] = v
    if wellnorm:
        # per-well robust z-score; uses only the well's own (unlabeled) logs, so it is valid at test time
        grp = X[LOGS].groupby(df["WELL"], sort=False)
        med, q25, q75 = grp.quantile(0.5), grp.quantile(0.25), grp.quantile(0.75)
        w = df["WELL"].values
        for c in LOGS:
            scale = ((q75[c] - q25[c]) / 1.349).reindex(w).values
            X[f"{c}_wz"] = ((X[c].values - med[c].reindex(w).values) / (scale + 1e-3)).astype("float32")
    for c in ["DEPTH_MD", "X_LOC", "Y_LOC", "Z_LOC"]:
        X[c] = df[c].astype("float32")
    for c in ["GROUP", "FORMATION"]:
        X[c] = df[c].map(cat_maps[c]).fillna(-1).astype("float32")
    if context:
        g = X[CTX_LOGS].groupby(df["WELL"], sort=False)
        for w in (15, 61):
            roll = g.rolling(w, center=True, min_periods=3)
            m = roll.mean().reset_index(level=0, drop=True).sort_index()
            s = roll.std().reset_index(level=0, drop=True).sort_index()
            for c in CTX_LOGS:
                X[f"{c}_m{w}"] = m[c].astype("float32")
                X[f"{c}_s{w}"] = s[c].astype("float32")
                X[f"{c}_d{w}"] = (X[c] - m[c]).astype("float32")
        for c in CTX_LOGS:
            X[f"{c}_grad"] = g[c].diff().astype("float32")
    return df, X


def fit_cat_maps(tr):
    return {c: {k: i for i, k in enumerate(sorted(tr[c].dropna().unique()))}
            for c in ["GROUP", "FORMATION"]}
