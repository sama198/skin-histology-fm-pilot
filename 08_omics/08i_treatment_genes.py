"""
Step 8i - Which TREATMENT-related genes can be read from the H&E?

Research question only: this does NOT tell which drug a patient should get.
  immunotherapy : checkpoint targets (PD-1, PD-L1, CTLA-4, LAG-3) and the part of the
                  18-gene T cell-inflamed profile (Ayers 2017) that is in this panel
  targeted      : MAPK pathway activity genes (MPAS, 2018). NOTE: BRAF/MEK drugs are chosen by a
                  MUTATION (BRAF V600). Xenium counts RNA and does not read that mutation.
  resistance    : MITF and AXL (Mueller 2014)

For every gene / signature, on the unseen block (same 4 spatial folds):
  r_frozen, r_multitask, r_colour : predicted vs measured
  ceiling   : best r ANY model could reach given the counting noise of the measurement.
              Patch counts are split at random into two halves; if the halves disagree,
              the "answer key" itself is noisy.
  r_tumour  : multitask r using tumour-rich patches only (is it more than "tumour vs skin"?)

Outputs: results/omics_treatment_genes.csv, results/figures/08i_treatment_genes.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.sparse import csc_matrix
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES, XEN = HERE.parent / "results", HERE / "data" / "xenium"
GEP18 = ["CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6", "HLA-DQA1", "HLA-DRB1",
         "HLA-E", "IDO1", "LAG3", "NKG7", "PDCD1LG2", "PSMB10", "STAT1", "TIGIT"]
MPAS10 = ["PHLDA1", "SPRY2", "SPRY4", "DUSP4", "DUSP6", "CCND1", "EPHA2", "EPHA4", "ETV4", "ETV5"]
SINGLE = {"immunotherapy": ["PDCD1", "CD274", "CTLA4", "LAG3", "TIGIT", "CD8A", "CXCL9", "CXCL10", "STAT1", "IDO1"],
          "targeted (MAPK)": ["DUSP6", "SPRY2", "ETV5", "CCND1", "KIT"],
          "resistance": ["MITF", "AXL"]}
ALIAS = {"PDCD1": "PD-1 (PDCD1)", "CD274": "PD-L1 (CD274)", "CTLA4": "CTLA-4", "LAG3": "LAG-3"}


def corr(a, b):
    return np.nan if a.std() == 0 or b.std() == 0 else np.corrcoef(a, b)[0, 1]


def main():
    xen = pd.read_csv(HERE / "data" / "patches.csv")
    with h5py.File(XEN / "cell_feature_matrix.h5") as f:
        m = f["matrix"]
        names = np.array([x.decode() for x in m["features/name"][:]])
        real = np.array([x.decode() for x in m["features/feature_type"][:]]) == "Gene Expression"
        X = csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
        bc = np.array([x.decode() for x in m["barcodes"][:]])
    panel = set(names[real])
    gep, mpas = [g for g in GEP18 if g in panel], [g for g in MPAS10 if g in panel]
    print(f"T cell-inflamed profile: {len(gep)}/18 genes in panel: {gep}")
    print(f"MAPK activity score:     {len(mpas)}/10 genes in panel: {mpas}")
    genes = sorted(set(gep + mpas + sum(SINGLE.values(), [])) & panel)
    idx = [np.where((names == g) & real)[0][0] for g in genes]
    cell = pd.DataFrame(X[idx].T.toarray(), columns=genes); cell["cell_id"] = bc
    pos = pd.read_parquet(XEN / "cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
    cell = cell.merge(pos, on="cell_id")
    cell["px"], cell["py"] = (cell.x_centroid // 100).astype(int), (cell.y_centroid // 100).astype(int)
    counts = xen[["px", "py"]].merge(cell.groupby(["px", "py"])[genes].sum().reset_index(), on=["px", "py"], how="left")
    assert len(counts) == len(xen) and not counts[genes].isna().any().any()
    assert (counts["CD8A"].values == xen["CD8A"].values).all(), "patch order mismatch"
    cnt, tot = counts[genes].values.astype(int), xen.total_counts.values

    def targets(c, t):
        """log-normalised genes + the two signatures (mean of z-scored genes)."""
        L = pd.DataFrame(np.log1p(c / t[:, None] * 1e4), columns=genes)
        Z = (L - L.mean()) / L.std().replace(0, 1)
        T = L[[g for v in SINGLE.values() for g in v if g in panel]].copy()
        T["T cell-inflamed score"], T["MAPK activity score"] = Z[gep].mean(axis=1), Z[mpas].mean(axis=1)
        return T
    Y = targets(cnt, tot); cols = list(Y.columns)

    # ---------- noise ceiling: split every count in two random halves ----------
    rng, blocks = np.random.default_rng(0), range(4)
    te_mask = {b: ((xen.block == b) & ~xen.border).values for b in blocks}
    rel = np.zeros((20, 4, len(cols)))
    for s in range(20):
        h1 = rng.binomial(cnt, 0.5); h2 = cnt - h1
        A, B = targets(h1, tot / 2).values, targets(h2, tot / 2).values
        for b in blocks:
            rel[s, b] = [corr(A[te_mask[b], j], B[te_mask[b], j]) for j in range(len(cols))]
    half = np.clip(np.nanmean(rel, 0), 0, 1)
    ceiling = np.sqrt(2 * half / (1 + half)).mean(0)        # Spearman-Brown, then sqrt

    # ---------- prediction on unseen blocks ----------
    frozen = np.load(HERE / "data/embeddings_ft/resnet18_skin_simclr.npz")["xen"]
    multi = [np.load(HERE / f"data/embeddings_ft/resnet18_multitask_fold{b}.npz")["xen"] for b in blocks]
    colour = np.load(HERE / "data/embeddings/colour.npy")
    mel = np.log1p(xen[["SOX10", "MLANA", "PRAME"]].values / tot[:, None] * 1e4).mean(1)
    tumour = mel > np.median(mel)
    R = {k: np.full((4, len(cols)), np.nan) for k in ["r_frozen", "r_multitask", "r_colour", "r_tumour", "r_tumour_colour"]}
    for b in blocks:
        tr, te = ((xen.block != b) & ~xen.border).values, te_mask[b]
        for key, E in [("r_frozen", frozen), ("r_multitask", multi[b]), ("r_colour", colour)]:
            h = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True))
            P = h.fit(E[tr], Y.values[tr]).predict(E[te])
            R[key][b] = [corr(P[:, j], Y.values[te, j]) for j in range(len(cols))]
            t = tumour[te]
            tk = {"r_multitask": "r_tumour", "r_colour": "r_tumour_colour"}.get(key)
            if tk and t.sum() >= 40:
                R[tk][b] = [corr(P[t, j], Y.values[te, j][t]) for j in range(len(cols))]
        print(f"block {b}: {te.sum()} test patches, {tumour[te].sum()} tumour-rich")
    out = pd.DataFrame({k: np.nanmean(v, 0) for k, v in R.items()}, index=cols)
    out["blocks_beating_colour"] = (R["r_multitask"] > R["r_colour"]).sum(0)
    out["ceiling"] = ceiling
    out["molecules_per_patch"] = [cnt[:, genes.index(c)].mean() if c in genes else np.nan for c in cols]
    grp = {g: k for k, v in SINGLE.items() for g in v}
    grp.update({"T cell-inflamed score": "immunotherapy", "MAPK activity score": "targeted (MAPK)"})
    out.insert(0, "group", [grp[c] for c in cols])
    out.round(3).to_csv(RES / "omics_treatment_genes.csv")
    print(out.round(2).to_string())

    # ---------- figure ----------
    out["o"] = out.group.map({"immunotherapy": 0, "targeted (MAPK)": 1, "resistance": 2})
    d = out.sort_values(["o", "r_multitask"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(12, 9))
    y = np.arange(len(d)) + (2 - d.o.values) * 0.9
    col = {"immunotherapy": "#257de0", "targeted (MAPK)": "#8a5cd1", "resistance": "#f47230"}
    ax.barh(y, d.r_multitask, color=[col[g] for g in d.group], height=0.65, zorder=2)
    ax.scatter(d.r_colour, y, marker="D", s=42, color="white", edgecolor="black", zorder=4, label="colour only")
    ax.scatter(d.ceiling, y, marker="|", s=260, lw=2.5, color="black", zorder=3, label="best possible (measurement noise)")
    ax.set_yticks(y); ax.set_yticklabels([ALIAS.get(i, i) for i in d.index], fontsize=11)
    for g, s in d.assign(y=y).groupby("group"):
        ax.text(1.02, s.y.mean(), g, color=col[g], fontsize=12, weight="bold", va="center")
    ax.set_xlim(min(0, d[["r_multitask", "r_colour"]].min().min() - 0.03), 1)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Pearson r on the unseen slide region (bar = our model trained on diagnosis + genes)")
    ax.set_title("Which treatment-related genes can be read from the H&E?\nOne Xenium melanoma, research only",
                 loc="left", fontsize=13)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(RES / "figures" / "08i_treatment_genes.png", dpi=130)
    print("saved figure")


if __name__ == "__main__":
    main()
