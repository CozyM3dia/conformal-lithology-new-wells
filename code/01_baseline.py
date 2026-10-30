import sys
import time
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

context = (sys.argv[1] == "ctx") if len(sys.argv) > 1 else True
tag = "ctx" if context else "noctx"
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"

tr, lb, hd, A = load_all()
cm = fit_cat_maps(tr)
tr, Xtr = build_features(tr, cm, context)
lb, Xlb = build_features(lb, cm, context)
hd, Xhd = build_features(hd, cm, context)
ytr, ylb, yhd = encode_labels(tr), encode_labels(lb), encode_labels(hd)
print(tag, "features:", Xtr.shape[1], flush=True)

# early-stopping validation = 10 held-out train wells (well-disjoint); not used elsewhere
gss = GroupShuffleSplit(n_splits=1, test_size=10, random_state=0)
i_fit, i_val = next(gss.split(Xtr, ytr, groups=tr["WELL"]))

params = dict(objective="multi:softprob", num_class=N_CLASS, eval_metric="mlogloss",
              tree_method="hist", device=dev, max_depth=8, learning_rate=0.1,
              subsample=0.8, colsample_bytree=0.8, max_bin=128, min_child_weight=5,
              random_state=0)
dfit = xgb.DMatrix(Xtr.iloc[i_fit], ytr[i_fit])
dval = xgb.DMatrix(Xtr.iloc[i_val], ytr[i_val])
t0 = time.time()
bst = xgb.train(params, dfit, num_boost_round=500, evals=[(dval, "val")],
                early_stopping_rounds=30, verbose_eval=50)
print("train time s:", round(time.time() - t0), "best_iter:", bst.best_iteration, flush=True)

out = {}
for name, X, y in [("val", Xtr.iloc[i_val], ytr[i_val]), ("open", Xlb, ylb), ("hidden", Xhd, yhd)]:
    p = bst.predict(xgb.DMatrix(X), iteration_range=(0, bst.best_iteration + 1))
    pred = p.argmax(1)
    out[name] = p
    print(f"{name:7s} penalty={penalty_score(y, pred, A):.4f}  acc={accuracy_score(y, pred):.4f}  "
          f"macroF1={f1_score(y, pred, average='macro'):.4f}  wF1={f1_score(y, pred, average='weighted'):.4f}", flush=True)

np.savez_compressed(RES + rf"\baseline_xgb_{tag}.npz", p_val=out["val"], p_open=out["open"], p_hidden=out["hidden"],
                    y_val=ytr[i_val], y_open=ylb, y_hidden=yhd,
                    well_val=tr["WELL"].values[i_val], well_open=lb["WELL"].values, well_hidden=hd["WELL"].values)
bst.save_model(RES + rf"\baseline_xgb_{tag}.json")
print("saved", flush=True)
