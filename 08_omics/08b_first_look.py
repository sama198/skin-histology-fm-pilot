"""
Step 8b - First look at the REAL 10x Xenium melanoma data (CC BY 4.0).

Makes two figures:
  08b_overview_and_zoom.png : whole H&E + cell map, then one zoomed window
                              with the real RNA dots drawn on the H&E.
  08b_cells_and_counts.png  : a few real cells, cropped from the H&E,
                              next to the genes Xenium counted inside them.

Input (in data/raw, data/xenium):
  he_image.ome.tif, he_imagealignment.csv      (H&E photo + alignment)
  cells.parquet, cell_feature_matrix.h5,
  transcripts.parquet, cell_boundaries.parquet  (from outs.zip)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import tifffile
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RAW, XEN = HERE / "data" / "raw", HERE / "data" / "xenium"
OUT = HERE.parent / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

UM_PER_XENIUM_PX = 0.2125           # Xenium morphology image pixel size (10x docs)
WIN_UM = 140                        # size of the zoom window, in micrometres
GROUPS = {                          # gene groups drawn as dots
    "Melanoma (SOX10, MLANA, PMEL, PRAME)": (["SOX10", "MLANA", "PMEL", "PRAME"], "#ff8c1a", "o"),
    "T cell (CD3E, CD8A)":                  (["CD3E", "CD8A"],                   "#19e68c", "s"),
    "Fibroblast / collagen (COL1A1)":       (["COL1A1"],                         "#3d8bff", "D"),
}
TABLE_GENES = ["SOX10", "MLANA", "PMEL", "PRAME", "CD3E", "CD8A", "CD4", "COL1A1"]

# ---------- 1. coordinates: micrometres  ->  H&E pixels ----------
M = np.loadtxt(RAW / "he_imagealignment.csv", delimiter=",")   # H&E px -> Xenium px
M_inv = np.linalg.inv(M)

def um_to_he(x_um, y_um):
    """Xenium micrometres -> H&E full-resolution pixel (col, row)."""
    px = np.vstack([np.asarray(x_um) / UM_PER_XENIUM_PX,
                    np.asarray(y_um) / UM_PER_XENIUM_PX,
                    np.ones(len(np.atleast_1d(x_um)))])
    he = M_inv @ px
    return he[0], he[1]

# ---------- 2. cell table + per-cell counts for our genes ----------
cells = pd.read_parquet(XEN / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
with h5py.File(XEN / "cell_feature_matrix.h5", "r") as f:
    m = f["matrix"]
    genes = [g.decode() for g in m["features"]["name"][:]]
    barcodes = [b.decode() for b in m["barcodes"][:]]
    data, indices, indptr = m["data"][:], m["indices"][:], m["indptr"][:]
    n_genes, n_cells = m["shape"][:]
# matrix is genes x cells, stored column by column (one column = one cell)
want = [g for g in TABLE_GENES if g in genes]
gidx = {genes.index(g): g for g in want}
counts = np.zeros((n_cells, len(want)), dtype=np.int32)
col_of = {gi: k for k, gi in enumerate(gidx)}
for c in range(n_cells):
    s, e = indptr[c], indptr[c + 1]
    for gi, v in zip(indices[s:e], data[s:e]):
        if gi in col_of:
            counts[c, col_of[gi]] = v
counts = pd.DataFrame(counts, columns=want)
counts["cell_id"] = barcodes
cells = cells.merge(counts, on="cell_id")
cells["tumour"] = cells[[g for g in ["SOX10", "MLANA", "PMEL", "PRAME"] if g in want]].sum(1)
cells["tcell"] = cells[[g for g in ["CD3E", "CD8A"] if g in want]].sum(1)
print(f"{len(cells):,} cells, {len(genes):,} genes. Our genes found: {want}")

# ---------- 3. choose a zoom window where tumour cells meet T cells ----------
b = 100
cells["bx"], cells["by"] = (cells.x_centroid // b).astype(int), (cells.y_centroid // b).astype(int)
g = cells.groupby(["bx", "by"]).agg(n_tum=("tumour", lambda s: (s >= 8).sum()),
                                     n_t=("tcell", lambda s: (s >= 3).sum()))
best = (np.minimum(g.n_tum, 2 * g.n_t)).idxmax()
cx, cy = (best[0] + 0.5) * b, (best[1] + 0.5) * b
x0, x1, y0, y1 = cx - WIN_UM / 2, cx + WIN_UM / 2, cy - WIN_UM / 2, cy + WIN_UM / 2
print(f"zoom window centre (um): {cx:.0f}, {cy:.0f}")

# ---------- 4. H&E: whole slide (small level) + zoom crop (full resolution) ----------
tif = tifffile.TiffFile(RAW / "he_image.ome.tif")
levels = tif.series[0].levels
thumb_level = 4
thumb = levels[thumb_level].asarray()
down = levels[0].shape[0] / levels[thumb_level].shape[0]

hx, hy = um_to_he([x0, x1, x0, x1], [y0, y0, y1, y1])
c0, c1 = int(hx.min()), int(np.ceil(hx.max()))
r0, r1 = int(hy.min()), int(np.ceil(hy.max()))
import zarr  # noqa: E402  lets us read a small crop without loading the 2 GB image
z = zarr.open(tif.series[0].aszarr(level=0), mode="r")
crop = np.asarray(z[r0:r1, c0:c1])

# ---------- 5. transcripts inside the window (read only what we need) ----------
all_genes = sorted({g for v in GROUPS.values() for g in v[0]})
tx = pq.read_table(XEN / "transcripts.parquet",
                   columns=["x_location", "y_location", "feature_name", "qv", "cell_id"],
                   filters=[("x_location", ">=", x0), ("x_location", "<", x1),
                            ("y_location", ">=", y0), ("y_location", "<", y1)]).to_pandas()
tx["feature_name"] = tx["feature_name"].astype(str)
tx = tx[(tx.qv >= 20) & tx.feature_name.isin(all_genes)]
tx["hc"], tx["hr"] = um_to_he(tx.x_location.values, tx.y_location.values)
print(f"{len(tx):,} high-quality transcripts of our genes in the window")

bnd = pq.read_table(XEN / "cell_boundaries.parquet").to_pandas()
win_cells = cells[(cells.x_centroid.between(x0, x1)) & (cells.y_centroid.between(y0, y1))]
bnd = bnd[bnd.cell_id.isin(win_cells.cell_id)]
bnd["hc"], bnd["hr"] = um_to_he(bnd.vertex_x.values, bnd.vertex_y.values)

# ---------- FIGURE 1: overview + zoom ----------
fig, ax = plt.subplots(2, 2, figsize=(15, 13))
ax[0, 0].imshow(thumb)
ax[0, 0].add_patch(Rectangle((c0 / down, r0 / down), (c1 - c0) / down, (r1 - r0) / down,
                             fill=False, ec="black", lw=2))
ax[0, 0].set_title("a) Whole real H&E section (black box = zoom)")

ccol, crow = um_to_he(cells.x_centroid.values, cells.y_centroid.values)
grey = (cells.tumour < 8) & (cells.tcell < 3)
ax[0, 1].scatter(ccol[grey] / down, crow[grey] / down, s=0.2, c="#cccccc", rasterized=True)
t = cells.tumour >= 8
ax[0, 1].scatter(ccol[t] / down, crow[t] / down, s=0.3, c="#ff8c1a", rasterized=True, label="melanoma-marker-high cell")
tt = (cells.tcell >= 3) & ~t
ax[0, 1].scatter(ccol[tt] / down, crow[tt] / down, s=1.5, c="#0a9e5c", rasterized=True, label="T-cell-marker-high cell")
ax[0, 1].set_xlim(0, thumb.shape[1]); ax[0, 1].set_ylim(thumb.shape[0], 0); ax[0, 1].set_aspect("equal")
ax[0, 1].legend(markerscale=12, loc="lower right", fontsize=9)
ax[0, 1].set_title(f"b) Same section: {len(cells):,} cells, coloured by what they EXPRESS")

ax[1, 0].imshow(crop)
ax[1, 0].set_title(f"c) Zoom {WIN_UM} µm: H&E only (what the model sees)")
ax[1, 1].imshow(crop)
for cid, poly in bnd.groupby("cell_id"):
    ax[1, 1].plot(poly.hc - c0, poly.hr - r0, color="white", lw=0.6, alpha=0.8)
for name, (gl, col, mk) in GROUPS.items():
    d = tx[tx.feature_name.isin(gl)]
    ax[1, 1].scatter(d.hc - c0, d.hr - r0, s=7, c=col, marker=mk, ec="black", lw=0.2, label=f"{name}: {len(d)}")
ax[1, 1].set_xlim(0, crop.shape[1]); ax[1, 1].set_ylim(crop.shape[0], 0)
ax[1, 1].legend(loc="lower right", fontsize=8, framealpha=0.9)
ax[1, 1].set_title("d) Same zoom + real Xenium RNA dots + cell outlines")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Real 10x Xenium Prime 5K melanoma (CC BY 4.0): H&E and RNA on the SAME section", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "08b_overview_and_zoom.png", dpi=130)
print("saved", OUT / "08b_overview_and_zoom.png")

# ---------- FIGURE 2: individual real cells + their counts ----------
wc = win_cells.copy()
pick = pd.concat([wc.sort_values("tumour", ascending=False).head(3),
                  wc[wc.CD8A > 0].sort_values("tcell", ascending=False).head(2) if "CD8A" in wc else wc.head(0),
                  wc[(wc.get("CD4", 0) > 0) & (wc.get("CD8A", 0) == 0)].sort_values("tcell", ascending=False).head(1),
                  wc[wc.COL1A1 > 0].sort_values("COL1A1", ascending=False).head(1) if "COL1A1" in wc else wc.head(0)]
                 ).drop_duplicates("cell_id").head(7)
half = 60   # H&E pixels around the cell (~16 µm)
fig, ax = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 6), gridspec_kw={"height_ratios": [1, 1]})
ax = np.atleast_2d(ax)
for k, (_, r) in enumerate(pick.iterrows()):
    pc, pr = um_to_he([r.x_centroid], [r.y_centroid])
    pc, pr = int(pc[0]), int(pr[0])
    ax[0, k].imshow(np.asarray(z[pr - half:pr + half, pc - half:pc + half]))
    p = bnd[bnd.cell_id == r.cell_id]
    ax[0, k].plot(p.hc - pc + half, p.hr - pr + half, color="white", lw=1)
    ax[0, k].set_title(r.cell_id, fontsize=9); ax[0, k].set_xticks([]); ax[0, k].set_yticks([])
    vals = [r[g] for g in want]
    colours = ["#ff8c1a" if g in ("SOX10", "MLANA", "PMEL", "PRAME") else
               "#19b36b" if g in ("CD3E", "CD8A", "CD4") else "#3d8bff" for g in want]
    ax[1, k].barh(want[::-1], vals[::-1], color=colours[::-1])
    ax[1, k].tick_params(labelsize=8)
    if k: ax[1, k].set_yticklabels([])
    ax[1, k].set_xlabel("RNA molecules", fontsize=8)
fig.suptitle("Real cells: what they LOOK like on H&E (top) and what Xenium COUNTED inside them (bottom)")
fig.tight_layout()
fig.savefig(OUT / "08b_cells_and_counts.png", dpi=140)
print("saved", OUT / "08b_cells_and_counts.png")
print(pick[["cell_id"] + want].to_string(index=False))
