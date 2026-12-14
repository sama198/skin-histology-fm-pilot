"""
Step 8c - Cut the real H&E into 100 µm patches and give each patch its GENE LABEL.

Why 100 µm: the pilot encoders learned on 100 x 100 µm tiles (Kriegsmann).
Same physical size = same "zoom" the encoder is used to.

For every patch:
  image  : H&E crop, 100 µm, saved as JPG (later resized to 224 px like the pilot)
  label  : sum of RNA counts of all cells whose centre is inside the patch,
           for a panel of marker genes, plus total counts and number of cells
  block  : which of 4 spatial blocks it belongs to (for honest testing)

Output: data/patches/*.jpg and data/patches.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import tifffile
import zarr
from scipy.sparse import csc_matrix
from PIL import Image

HERE = Path(__file__).resolve().parent
RAW, XEN = HERE / "data" / "raw", HERE / "data" / "xenium"
PATCH_DIR = HERE / "data" / "patches"
PATCH_DIR.mkdir(parents=True, exist_ok=True)

PATCH_UM = 100
MIN_CELLS = 10                     # skip patches that are mostly empty glass
UM_PER_XENIUM_PX = 0.2125
GENES = {
    "melanocytic":   ["SOX10", "MLANA", "PRAME", "MITF", "DCT"],
    "T cell":        ["CD3E", "CD8A", "CD4"],
    "exhaustion":    ["PDCD1", "LAG3", "HAVCR2", "TOX"],
    "other immune":  ["CD68", "CD163", "MS4A1"],
    "stroma/vessel": ["PDGFRA", "PECAM1"],
    "proliferation": ["MKI67", "TOP2A"],
}
ALL = [g for v in GENES.values() for g in v]

# ---------- coordinates ----------
M_inv = np.linalg.inv(np.loadtxt(RAW / "he_imagealignment.csv", delimiter=","))
def um_to_he(x, y):
    p = M_inv @ np.vstack([np.asarray(x) / UM_PER_XENIUM_PX, np.asarray(y) / UM_PER_XENIUM_PX, np.ones(len(x))])
    return p[0], p[1]

# ---------- counts per cell (genes x cells sparse matrix) ----------
with h5py.File(XEN / "cell_feature_matrix.h5", "r") as f:
    m = f["matrix"]
    names = np.array([x.decode() for x in m["features"]["name"][:]])
    ftype = np.array([x.decode() for x in m["features"]["feature_type"][:]])
    barcodes = np.array([x.decode() for x in m["barcodes"][:]])
    X = csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
is_gene = ftype == "Gene Expression"
total = np.asarray(X[is_gene].sum(0)).ravel()
idx = [int(np.where(names == g)[0][0]) for g in ALL]
C = pd.DataFrame(X[idx].T.toarray(), columns=ALL)
C["total_counts"], C["cell_id"] = total, barcodes

cells = pd.read_parquet(XEN / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"]).merge(C, on="cell_id")
cells["px"], cells["py"] = (cells.x_centroid // PATCH_UM).astype(int), (cells.y_centroid // PATCH_UM).astype(int)

agg = cells.groupby(["px", "py"]).agg(n_cells=("cell_id", "size"), **{g: (g, "sum") for g in ALL + ["total_counts"]})
agg = agg[agg.n_cells >= MIN_CELLS].reset_index()
print(f"{len(agg):,} patches of {PATCH_UM} µm with >= {MIN_CELLS} cells")

# ---------- spatial blocks: 2 x 2 split at the median x and y ----------
mx, my = agg.px.median(), agg.py.median()
agg["block"] = (agg.px >= mx).astype(int) + 2 * (agg.py >= my).astype(int)
# patches touching a block border are flagged; they are never used for testing
agg["border"] = ((agg.px - mx).abs() <= 1) | ((agg.py - my).abs() <= 1)

# ---------- cut H&E crops ----------
tif = tifffile.TiffFile(RAW / "he_image.ome.tif")
z = zarr.open(tif.series[0].aszarr(level=0), mode="r")
paths = []
for _, r in agg.iterrows():
    x0, y0 = r.px * PATCH_UM, r.py * PATCH_UM
    hc, hr = um_to_he([x0, x0 + PATCH_UM, x0, x0 + PATCH_UM], [y0, y0, y0 + PATCH_UM, y0 + PATCH_UM])
    c0, c1, r0, r1 = int(hc.min()), int(np.ceil(hc.max())), int(hr.min()), int(np.ceil(hr.max()))
    crop = np.asarray(z[max(r0, 0):r1, max(c0, 0):c1])
    p = PATCH_DIR / f"p_{r.px}_{r.py}.jpg"
    Image.fromarray(crop).save(p, quality=92)
    paths.append(str(p))
agg["path"] = paths
agg.to_csv(HERE / "data" / "patches.csv", index=False)
print(agg.groupby("block").size().rename("patches per block").to_string())
print(f"crop size ~{crop.shape[1]}x{crop.shape[0]} px  -> saved", HERE / "data" / "patches.csv")
