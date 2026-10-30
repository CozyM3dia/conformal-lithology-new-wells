"""Transformer out-of-fold probabilities on the 108 labelled FORCE wells (train+open), same 6 well-level folds as 24_baseline_cv.py / 30_baseline_cv_oof.py.
Architecture and training as 14_deep.py (transformer, 256-sample windows, class-weighted CE, OneCycle, early stopping on 10% of the fit wells).
Hidden wells are not loaded for training or evaluation. arg1 = number of seeds (default 2); output results/deep_cv_oof.npz (rows follow the 30_ OOF order)."""
import math
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
MAX_EPOCHS, F_ES = 12, 0.10
L, STRIDE_TR, STRIDE_INF, BATCH = 256, 128, 128, 64
dev = torch.device("cuda")

tr, lb, hd, A = load_all()
del hd
df = pd.concat([tr, lb], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, False, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
span = {w: (int(np.where(wells == w)[0][0]), int(np.where(wells == w)[0][-1]) + 1) for w in uw}
perm = list(np.random.default_rng(0).permutation(uw))
folds = [perm[i::6] for i in range(6)]
Xnum_raw = X.values[:, :44].astype(np.float32)
mask = np.isnan(Xnum_raw[:, :20]).astype(np.float32)
cat = np.stack([X["GROUP"].values, X["FORMATION"].values], 1).astype(np.int64) + 1
n_g, n_f = len(cm["GROUP"]) + 2, len(cm["FORMATION"]) + 2
y_t = torch.tensor(y, dtype=torch.long, device=dev)
cat_t = torch.tensor(cat, device=dev)
print(f"rows {len(y):,} wells {len(uw)} device {torch.cuda.get_device_name(0)}", flush=True)


class Net(nn.Module):
    def __init__(self, c_in=64, d=64):
        super().__init__()
        self.eg, self.ef = nn.Embedding(n_g, 8), nn.Embedding(n_f, 16)
        self.inp = nn.Linear(c_in + 24, d)
        pe = torch.zeros(L, d)
        pos = torch.arange(L).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True), 3)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(d, N_CLASS)

    def forward(self, xn, xc):
        h = self.inp(torch.cat([xn, self.eg(xc[..., 0]), self.ef(xc[..., 1])], -1))
        return self.out(self.drop(self.enc(h + self.pe[: h.shape[1]])))


def windows(ws, rng=None, stride=STRIDE_TR):
    st = []
    for w in ws:
        a, b = span[w]
        off = int(rng.integers(0, stride)) if rng is not None else 0
        s = list(range(a + off, b - L + 1, stride))
        if not s or s[-1] != b - L:
            s.append(b - L)
        st += s
    return np.array(st, dtype=np.int64)


def batch(Xn, starts):
    idx = torch.as_tensor(starts, device=dev)[:, None] + torch.arange(L, device=dev)[None, :]
    return Xn[idx], cat_t[idx], y_t[idx]


@torch.no_grad()
def predict_well(model, Xn, w):
    a, b = span[w]
    starts = windows([w], None, STRIDE_INF)
    P = torch.zeros(b - a, N_CLASS, device=dev)
    C = torch.zeros(b - a, 1, device=dev)
    model.eval()
    for i in range(0, len(starts), 128):
        s = starts[i:i + 128]
        xb, cb, _ = batch(Xn, s)
        pr = F.softmax(model(xb, cb), -1)
        for j, st in enumerate(s):
            P[st - a: st - a + L] += pr[j]
            C[st - a: st - a + L] += 1
    return (P / C).cpu().numpy()


oof = np.zeros((SEEDS, len(y), N_CLASS), np.float32)
t0 = time.time()
for fi, test_w in enumerate(folds):
    rng = np.random.default_rng(500 + fi)
    fit_all = [w for w in uw if w not in set(test_w)]
    fit_all = list(rng.permutation(fit_all))
    n_es = int(round(F_ES * len(fit_all)))
    es_w, fit_w = fit_all[:n_es], fit_all[n_es:]
    fit_rows = np.concatenate([np.arange(*span[w]) for w in fit_w])
    mu, sd = np.nanmean(Xnum_raw[fit_rows], 0), np.nanstd(Xnum_raw[fit_rows], 0) + 1e-6
    Xn = np.nan_to_num((Xnum_raw - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10)
    Xn = torch.tensor(np.hstack([Xn, mask]), dtype=torch.float32, device=dev)
    cnt = np.bincount(y[fit_rows], minlength=N_CLASS).astype(float) + 1
    cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
    cw = torch.tensor(cw / cw.min(), dtype=torch.float32, device=dev)
    for sd_ in range(SEEDS):
        t1 = time.time()
        torch.manual_seed(sd_)
        model = Net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=MAX_EPOCHS * (len(windows(fit_w)) // BATCH + 2))
        best, best_state, bad = 1e9, None, 0
        erng = np.random.default_rng(sd_)
        for ep in range(MAX_EPOCHS):
            model.train()
            st = windows(fit_w, erng)
            erng.shuffle(st)
            for i in range(0, len(st), BATCH):
                xb, cb, yb = batch(Xn, st[i:i + BATCH])
                loss = F.cross_entropy(model(xb, cb).reshape(-1, N_CLASS), yb.reshape(-1), weight=cw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
            pe_ = np.concatenate([predict_well(model, Xn, w)[::3] for w in es_w])
            ye = np.concatenate([y[span[w][0]:span[w][1]][::3] for w in es_w])
            vl = log_loss(ye, np.clip(pe_, 1e-7, 1), labels=list(range(N_CLASS)))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 3:
                    break
        model.load_state_dict(best_state)
        for w in test_w:
            a, b = span[w]
            oof[sd_, a:b] = predict_well(model, Xn, w)
        te = np.concatenate([np.arange(*span[w]) for w in test_w])
        print(f"fold {fi} seed {sd_}: penalty {penalty_score(y[te], oof[sd_, te].argmax(1), A):.4f} epochs {ep + 1} ({time.time() - t1:.0f}s; total {time.time() - t0:.0f}s)", flush=True)
        del model, opt
    del Xn
    torch.cuda.empty_cache()
fold_of = pd.Series(wells).map({w: fi for fi, tw in enumerate(folds) for w in tw}).values.astype(np.int8)
np.savez_compressed(RES + r"\deep_cv_oof.npz", oof=oof.astype(np.float16), y=y, wells=wells.astype("U16"), fold_of=fold_of)
print("saved", flush=True)
