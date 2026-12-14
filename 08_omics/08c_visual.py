"""
Visual explainer of Step 8c: real H&E, real 100 µm grid, real cells, real gene counts.
Run:  python 08c_visual.py
Out:  08c_visual.html (one self-contained file)
"""
from pathlib import Path
import base64, io, json
import h5py
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
RAW, XEN = HERE / "data" / "raw", HERE / "data" / "xenium"
UM, PX = 100, 0.2125
GENES = ["SOX10", "MLANA", "PRAME", "CD3E", "CD8A", "CD4"]

def b64(img, q):
    f = io.BytesIO(); img.convert("RGB").save(f, "JPEG", quality=q)
    return base64.b64encode(f.getvalue()).decode()

M_inv = np.linalg.inv(np.loadtxt(RAW / "he_imagealignment.csv", delimiter=","))
def um_to_he(x, y):
    p = M_inv @ np.vstack([np.asarray(x) / PX, np.asarray(y) / PX, np.ones(len(x))])
    return p[0], p[1]

# tissue overview, turned 90 degrees so that it is wide
levels = tifffile.TiffFile(RAW / "he_image.ome.tif").series[0].levels
H, W = levels[0].shape[:2]
over = Image.fromarray(levels[4].asarray()).transpose(Image.Transpose.ROTATE_90)
def overview(c, r):                       # full-res H&E pixel -> fraction of the turned overview
    return np.asarray(r) / H, 1 - np.asarray(c) / W

# marker genes per cell
with h5py.File(XEN / "cell_feature_matrix.h5", "r") as f:
    m = f["matrix"]
    names = np.array([x.decode() for x in m["features"]["name"][:]])
    ids = [x.decode() for x in m["barcodes"][:]]
    X = csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
C = pd.DataFrame(X[[int(np.where(names == g)[0][0]) for g in GENES]].T.toarray(), columns=GENES)
C["cell_id"] = ids
cells = pd.read_parquet(XEN / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"]).merge(C, on="cell_id")
cells["px"], cells["py"] = (cells.x_centroid // UM).astype(int), (cells.y_centroid // UM).astype(int)
mel, tc = cells[GENES[:3]].sum(axis=1), cells[GENES[3:]].sum(axis=1)
cells["kind"] = np.where((mel == 0) & (tc == 0), 0, np.where(mel >= tc, 1, 2))
groups = dict(list(cells.groupby(["px", "py"])))

out = []
for r in pd.read_csv(HERE / "data" / "patches.csv").itertuples():
    x0, y0 = r.px * UM, r.py * UM
    hc, hr = um_to_he([x0, x0 + UM, x0 + UM, x0], [y0, y0, y0 + UM, y0 + UM])
    ox, oy = overview(hc, hr)
    g = groups[(r.px, r.py)]
    assert len(g) == r.n_cells and all(g[k].sum() == getattr(r, k) for k in GENES)
    cc, cr = um_to_he(g.x_centroid, g.y_centroid)
    fx, fy = overview(cc, cr)             # same turn for the picture and for its cells
    u, v = (fx - ox.min()) / np.ptp(ox), (fy - oy.min()) / np.ptp(oy)
    img = Image.open(HERE / "data" / "patches" / f"p_{r.px}_{r.py}.jpg").transpose(Image.Transpose.ROTATE_90)
    out.append(dict(b=[round(float(t), 5) for t in (ox.min(), oy.min(), np.ptp(ox), np.ptp(oy))],
                    g=[int(getattr(r, k)) for k in GENES], k=int(r.block), e=int(r.border),
                    c=[[int(a * 1000), int(b * 1000), int(t)] for a, b, t in zip(u, v, g.kind)],
                    i=b64(img.resize((224, 224)), 68)))

D = dict(genes=GENES, w=over.width, h=over.height, over=b64(over, 80), p=out)
html = (HERE / "08c_visual_template.html").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")))
(HERE / "08c_visual.html").write_text(html)
print(len(out), "patches", round(len(html) / 1e6, 1), "MB")
