import sys
import numpy as np
import pandas as pd

D = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\data"
tr = pd.read_csv(D + r"\force2020_extracted\train.csv", sep=";")
lb_x = pd.read_csv(D + r"\force2020_github\leaderboard_test_features.csv", sep=";")
lb_y = pd.read_csv(D + r"\force2020_github\leaderboard_test_target.csv", sep=";")
hd = pd.read_csv(D + r"\force2020_github\hidden_test.csv", sep=";")
A = np.load(D + r"\force2020_github\penalty_matrix.npy")

print("train", tr.shape, "| lb_x", lb_x.shape, "| lb_y", lb_y.shape, "| hidden", hd.shape)
print("penalty matrix", A.shape, "diag max", np.abs(np.diag(A)).max(), "min/max", A.min(), A.max())
print("\ncolumns train:", list(tr.columns))
print("\ncolumns lb_y:", list(lb_y.columns))
print("cols only in hidden:", sorted(set(hd.columns) - set(tr.columns)))
print("cols only in train:", sorted(set(tr.columns) - set(hd.columns)))
for name, df in [("train", tr), ("lb_x", lb_x), ("hidden", hd)]:
    print(f"\n{name}: wells={df['WELL'].nunique()}  rows={len(df)}")
    print("  rows/well min/med/max:", df.groupby("WELL").size().agg(["min", "median", "max"]).tolist())
    print("  X,Y range:", df["X_LOC"].min(), df["X_LOC"].max(), df["Y_LOC"].min(), df["Y_LOC"].max())
print("\nwell overlap train/lb:", len(set(tr.WELL) & set(lb_x.WELL)), " train/hidden:", len(set(tr.WELL) & set(hd.WELL)), " lb/hidden:", len(set(lb_x.WELL) & set(hd.WELL)))
lab = "FORCE_2020_LITHOFACIES_LITHOLOGY"
print("\nlabel dist train (%):\n", (tr[lab].value_counts(normalize=True) * 100).round(2).to_string())
print("\nlabel dist hidden (%):\n", (hd[lab].value_counts(normalize=True) * 100).round(2).to_string())
print("\nlb_y label col:", [c for c in lb_y.columns][:5])
print("\nmissing % train (top 12):\n", (tr.isna().mean() * 100).round(1).sort_values(ascending=False).head(12).to_string())
print("\nconfidence dist train:", tr["FORCE_2020_LITHOFACIES_CONFIDENCE"].value_counts(dropna=False).to_dict())
print("\nsample wells train:", list(tr.WELL.unique()[:5]), " hidden:", list(hd.WELL.unique()[:5]))
