"""RQ3 (deep): sequence models over depth on the same rep-0 folds as 12_families.py / 06b_block_save.py.
Each well is a depth sequence; windows of 256 samples (38 m); models are non-causal, per-sample 12-class outputs.
Inputs: 20 logs + 20 per-well robust-z logs + depth/X/Y/Z, standardised on the fit wells, NaN -> 0 plus 20 missing-value masks,
plus embeddings of GROUP and FORMATION.  Unlike 12_families.py the deep nets train on ALL rows of the fit wells (windows),
and are evaluated on every 3rd row of calibration/test wells (same rows as 12_families.py).
Models: cnn (dilated residual TCN), bigru (2-layer bidirectional GRU), transformer (3-layer encoder, sinusoidal positions)."""
import math
import os
import sys
import time
import zlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, log_loss

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import *  # noqa

FAMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["cnn", "bigru", "transformer"]
MAX_EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
F_CAL, F_ES, S_EV = 0.35, 0.10, 3
L, STRIDE_TR, STRIDE_INF, BATCH = 256, 128, 128, 64
ONLY = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None   # e.g. "block:q16"
OUTCSV = RES + r"\families_deep_rows.csv"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)

tr, lb, hd, A = load_all()
df = pd.concat([tr, lb, hd], ignore_index=True)
cm = fit_cat_maps(df)
df, X = build_features(df, cm, False, True)
y = encode_labels(df)
wells = df["WELL"].values
uw = pd.Series(wells).drop_duplicates().tolist()
span = {w: (int(np.where(wells == w)[0][0]), int(np.where(wells == w)[0][-1]) + 1) for w in uw}
quad = {w: w.split("/")[0] for w in uw}
GROUPS = {"q16": ["16"], "q25": ["25"], "q31": ["31"], "q34": ["34"], "q35": ["35"],
          "other": ["7", "15", "17", "26", "29", "30", "32", "33", "36"]}
folds_block = {g: [w for w in uw if quad[w] in qs] for g, qs in GROUPS.items()}
sizes = [len(v) for v in folds_block.values()]
rep = 0
perm = list(np.random.default_rng(100 + rep).permutation(uw))
cuts = np.cumsum([0] + sizes)
folds_rand = {f"r{i}": perm[cuts[i]:cuts[i + 1]] for i in range(len(sizes))}

Xnum_raw = X.values[:, :44].astype(np.float32)           # 20 logs + 20 wz + DEPTH/X/Y/Z
mask = np.isnan(Xnum_raw[:, :20]).astype(np.float32)
cat = np.stack([X["GROUP"].values, X["FORMATION"].values], 1).astype(np.int64) + 1
n_g, n_f = len(cm["GROUP"]) + 2, len(cm["FORMATION"]) + 2
y_t = torch.tensor(y, dtype=torch.long, device=dev)
cat_t = torch.tensor(cat, device=dev)
mask_t = torch.tensor(mask, device=dev)

done = set()
if os.path.exists(OUTCSV):
    d0 = pd.read_csv(OUTCSV)
    done = set(zip(d0.family, d0.scheme, d0.fold))


class Net(nn.Module):
    def __init__(self, kind, c_in=64, d=64):
        super().__init__()
        self.kind = kind
        self.eg, self.ef = nn.Embedding(n_g, 8), nn.Embedding(n_f, 16)
        self.inp = nn.Linear(c_in + 24, d)
        if kind == "cnn":
            self.blocks = nn.ModuleList([nn.ModuleDict(dict(
                c1=nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil), n=nn.BatchNorm1d(d), c2=nn.Conv1d(d, d, 1))) for dil in (1, 2, 4, 8, 16)])
        elif kind == "bigru":
            self.rnn = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            d = 2 * d
        elif kind == "transformer":
            pe = torch.zeros(L, d)
            pos = torch.arange(L).unsqueeze(1)
            div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            self.register_buffer("pe", pe)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True), 3)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(d, N_CLASS)

    def forward(self, xn, xc):
        h = torch.cat([xn, self.eg(xc[..., 0]), self.ef(xc[..., 1])], -1)
        h = self.inp(h)
        if self.kind == "cnn":
            h = h.transpose(1, 2)
            for b in self.blocks:
                h = h + b["c2"](self.drop(F.gelu(b["n"](b["c1"](h)))))
            h = h.transpose(1, 2)
        elif self.kind == "bigru":
            h, _ = self.rnn(h)
        else:
            h = self.enc(h + self.pe[: h.shape[1]])
        return self.out(self.drop(h))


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


def cq(s, a):
    n = len(s)
    return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - a)) / n), method="higher")


def crc_units(units, a):
    m = len(units)
    if m == 0 or a * (m + 1) <= 1:
        return np.inf
    allv = np.concatenate(units)
    grid = np.unique(np.quantile(allv, np.linspace(0, 1, 801)))
    R = np.mean([1.0 - np.searchsorted(np.sort(s), grid, side="right") / len(s) for s in units], axis=0)
    ok = np.where((m / (m + 1)) * R + 1.0 / (m + 1) <= a)[0]
    return grid[ok[0]] if len(ok) else np.inf


def ece(P, yt, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1.0 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == yt[m]).mean() - conf[m].mean())
    return e


t0 = time.time()
for scheme, folds in (("block", folds_block), ("randwell", folds_rand)):
    for fold, test_w in folds.items():
        if ONLY is not None and f"{scheme}:{fold}" not in ONLY:
            continue
        todo = [f for f in FAMS if (f, scheme, fold) not in done]
        if not todo:
            continue
        rng = np.random.default_rng(1000 * rep + zlib.crc32(fold.encode()) % 997)
        rest = list(rng.permutation([w for w in uw if w not in set(test_w)]))
        n_cal, n_es = int(round(F_CAL * len(rest))), int(round(F_ES * len(rest)))
        cal_w, es_w, fit_w = rest[:n_cal], rest[n_cal:n_cal + n_es], rest[n_cal + n_es:]
        fit_rows = np.concatenate([np.arange(*span[w]) for w in fit_w])
        mu, sd = np.nanmean(Xnum_raw[fit_rows], 0), np.nanstd(Xnum_raw[fit_rows], 0) + 1e-6
        Xn = np.nan_to_num((Xnum_raw - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10)
        Xn = torch.tensor(np.hstack([Xn, mask]), dtype=torch.float32, device=dev)
        cnt = np.bincount(y[fit_rows], minlength=N_CLASS).astype(float) + 1
        cw = np.clip((cnt.sum() / (N_CLASS * cnt)) ** 0.5, 1, None)
        cw = torch.tensor(cw / cw.min(), dtype=torch.float32, device=dev)
        for fam in todo:
            t1 = time.time()
            torch.manual_seed(0)
            model = Net(fam).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=MAX_EPOCHS * (len(windows(fit_w)) // BATCH + 2))
            best, best_state, bad = 1e9, None, 0
            erng = np.random.default_rng(0)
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
                # early stopping on es wells (every 3rd row)
                pe = np.concatenate([predict_well(model, Xn, w)[::S_EV] for w in es_w])
                ye = np.concatenate([y[span[w][0]:span[w][1]][::S_EV] for w in es_w])
                vl = log_loss(ye, np.clip(pe, 1e-7, 1), labels=list(range(N_CLASS)))
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 3:
                        break
            model.load_state_dict(best_state)
            ev = lambda ws: (np.concatenate([predict_well(model, Xn, w)[::S_EV] for w in ws]),
                             np.concatenate([y[span[w][0]:span[w][1]][::S_EV] for w in ws]),
                             np.concatenate([np.full(len(y[span[w][0]:span[w][1]][::S_EV]), i) for i, w in enumerate(ws)]))
            pc, yc, wc = ev(cal_w)
            pt, yt, wt = ev(test_w)
            sc = 1 - pc[np.arange(len(yc)), yc]
            units = [sc[wc == i] for i in range(len(cal_w))]
            pred = pt.argmax(1)
            base = dict(family=fam, scheme=scheme, fold=fold, iters=ep + 1, n_fit=len(fit_rows), n_test=len(yt),
                        penalty=penalty_score(yt, pred, A), acc=float((pred == yt).mean()),
                        macro_f1=f1_score(yt, pred, average="macro"), logloss=log_loss(yt, np.clip(pt, 1e-7, 1), labels=list(range(N_CLASS))),
                        ece=ece(pt, yt), secs=time.time() - t1)
            out = []
            for a in (0.1, 0.05):
                for meth, q in (("pooled", cq(sc, a)), ("crc_well", crc_units(units, a))):
                    S = (1 - pt) <= q
                    cov = S[np.arange(len(yt)), yt]
                    size = S.sum(1)
                    pw = [cov[wt == i].mean() for i in range(len(test_w))]
                    out.append(dict(base, alpha=a, method=meth, cov_w=np.mean(pw), cov_s=cov.mean(), size=size.mean(), single=(size == 1).mean(),
                                    share_wells_lt80=float(np.mean(np.array(pw) < 0.8))))
            pd.DataFrame(out).to_csv(OUTCSV, mode="a", header=not os.path.exists(OUTCSV), index=False)
            print(f"{fam:11s} {scheme:8s} {fold:6s} pen={base['penalty']:.3f} acc={base['acc']:.3f} ece={base['ece']:.3f} epochs={ep + 1} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
            del model, opt
        del Xn
        torch.cuda.empty_cache()
print("finished", flush=True)
