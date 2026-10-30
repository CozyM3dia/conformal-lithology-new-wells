"""Parse the 223 GeoLink LAS files into one table and describe it (curves, label codes, overlap with FORCE wells)."""
import glob
import os
import re
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3\code")
from common import DATA, load_all

src = DATA + r"\geolink_extracted"
files = sorted(glob.glob(src + r"\*.las"))
frames, curve_count, bad = [], {}, []
for f in files:
    name = os.path.basename(f)[:-4]
    well = re.sub(r"^(\d+)_(\d+)-", r"\1/\2-", name)
    try:
        txt = open(f, encoding="utf-8", errors="replace").read().replace("\r", "")
        head, data = re.split(r"\n~A[^\n]*\n", txt, maxsplit=1)
        csec = re.split(r"\n~C[^\n]*\n", head, maxsplit=1)[1].split("\n~")[0]
        curves = [re.match(r"\s*([^\s.:]+)", ln).group(1).upper() for ln in csec.split("\n") if ln.strip() and not ln.strip().startswith("#")]
        null = -999.25
        m = re.search(r"^\s*NULL\s*\.\s*(\S+)", head, flags=re.M)
        if m:
            null = float(m.group(1))
        df = pd.read_csv(pd.io.common.StringIO(data), sep=r"\s+", header=None, names=curves, engine="python" if False else "c")
        df = df.replace(null, np.nan)
        df.insert(0, "WELL", well)
        frames.append(df)
        for c in curves:
            curve_count[c] = curve_count.get(c, 0) + 1
    except Exception as e:
        bad.append((name, str(e)[:80]))
G = pd.concat(frames, ignore_index=True)
G.to_parquet(DATA + r"\geolink.parquet")
print(f"parsed wells: {G.WELL.nunique()} / {len(files)} files; rows: {len(G):,}; failures: {len(bad)} {bad[:3]}")
print("curve presence (wells having the curve):", dict(sorted(curve_count.items(), key=lambda kv: -kv[1])[:20]))
lith = G["LITHOLOGY_GEOLINK"]
print("LITHOLOGY_GEOLINK non-null rows:", int(lith.notna().sum()), f"({lith.notna().mean():.1%}); wells with any label:", int(G[lith.notna()].WELL.nunique()))
vc = lith.dropna().astype(int).value_counts().sort_index()
wc = G[lith.notna()].assign(c=lambda d: d.LITHOLOGY_GEOLINK.astype(int)).groupby("c").WELL.nunique()
print("code: rows (wells)  ->", {int(k): f"{int(v):,} ({int(wc.get(k, 0))})" for k, v in vc.items()})
quad = G.drop_duplicates("WELL").WELL.str.extract(r"^(\d+)/")[0]
print("wells per quadrant:", quad.value_counts().sort_index().to_dict())
tr, lb, hd, A = load_all()
force = set(pd.concat([tr, lb, hd]).WELL.unique())
gl = set(G.WELL.unique())
print(f"FORCE wells: {len(force)}  GeoLink wells: {len(gl)}  overlap by name: {len(force & gl)}  GeoLink-only: {len(gl - force)}  FORCE-only: {len(force - gl)}")
print("GeoLink-only examples:", sorted(gl - force)[:8])
