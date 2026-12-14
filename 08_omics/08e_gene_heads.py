"""
Step 8e - Head A: predict each patch's genes from the frozen encoder's fingerprint.

  fingerprint (512 numbers)  ->  ridge regression  ->  predicted gene levels
  answer key = real Xenium counts of that patch (log-normalised)

Honest testing (spatial cross-validation):
  the slide is split into 4 blocks; train on 3, test on the 4th, repeat 4 times.
  Patches on the border between blocks are never tested (neighbours look alike).

Scores:
  Pearson r per gene        (do predictions go up and down with the real values?)
  AUROC "tumour-rich patch" (melanocytic score above the median: yes / no)

Outputs: results/omics_gene_r.csv, results/figures/08e_*.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIG = RES / "figures"
EMB = HERE / "data" / "embeddings"
ENCODERS = ["random", "colour", "imagenet", "skin_ssl"]
COLOURS = {"random": "#00b894", "colour": "#8a8a8a", "imagenet": "#f47230", "skin_ssl": "#257de0"}
GROUPS = {
    "melanocytic": ["SOX10", "MLANA", "PRAME", "MITF", "DCT"],
    "T cell": ["CD3E", "CD8A", "CD4"],
    "exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TOX"],
    "other immune": ["CD68", "CD163", "MS4A1"],
    "stroma/vessel": ["PDGFRA", "PECAM1"],
    "proliferation": ["MKI67", "TOP2A"],
}
GENES = [g for v in GROUPS.values() for g in v]

df = pd.read_csv(HERE / "data" / "patches.csv")
Y = np.log1p(df[GENES].values / df.total_counts.values[:, None] * 1e4)      # log CP10k
mel = Y[:, :3].mean(1)                                                       # SOX10, MLANA, PRAME
tumour_rich = (mel > np.median(mel)).astype(int)

def head():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True))

rows, oof = [], {}
for enc in ENCODERS:
    X = np.load(EMB / f"{enc}.npy")
    P = np.full_like(Y, np.nan)
    for b in range(4):
        tr = (df.block != b) & ~df.border
        te = (df.block == b) & ~df.border
        P[te.values] = head().fit(X[tr.values], Y[tr.values]).predict(X[te.values])
        for gi, g in enumerate(GENES):
            r = pearsonr(P[te.values, gi], Y[te.values, gi])[0]
            rows.append(dict(encoder=enc, block=b, gene=g, r=r))
        auc = roc_auc_score(tumour_rich[te.values], P[te.values, :3].mean(1))
        rows.append(dict(encoder=enc, block=b, gene="AUROC tumour-rich", r=auc))
    oof[enc] = P

res = pd.DataFrame(rows)
res.to_csv(RES / "omics_gene_r.csv", index=False)
tab = res.groupby(["encoder", "gene"]).r.mean().unstack(0)[ENCODERS]
tab = tab.loc[GENES + ["AUROC tumour-rich"]]
print("Mean over the 4 spatial blocks (Pearson r per gene; last row = AUROC):\n")
print(tab.round(2).to_string())
grp = pd.DataFrame({k: tab.loc[v].mean() for k, v in GROUPS.items()}).T
print("\nMean r per gene group:\n", grp.round(2).to_string())

# ---------- figure 1: which encoder predicts which gene ----------
fig, ax = plt.subplots(figsize=(14, 5.2))
w = 0.2
x = np.arange(len(GENES))
for i, enc in enumerate(ENCODERS):
    ax.bar(x + (i - 1.5) * w, tab.loc[GENES, enc], width=w - 0.02, color=COLOURS[enc], label=enc)
ax.set_xticks(x); ax.set_xticklabels(GENES, rotation=45, ha="right")
ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel("Pearson r on unseen blocks")
pos = 0
for k, v in GROUPS.items():
    ax.text(pos + len(v) / 2 - 0.5, ax.get_ylim()[1] * 0.97, k, ha="center", va="top", fontsize=10, color="#5b6170")
    if pos: ax.axvline(pos - 0.5, color="#cccccc", lw=0.8)
    pos += len(v)
ax.legend(ncol=4, loc="upper right", bbox_to_anchor=(1, 1.13), frameon=False)
ax.set_title("Can each frozen encoder predict a patch's genes from its H&E?  (real Xenium melanoma, spatial CV)",
             loc="left", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "08e_gene_prediction.png", dpi=140)

# ---------- figure 2: virtual IHC map (out-of-fold predictions), in H&E orientation ----------
import tifffile
M_inv = np.linalg.inv(np.loadtxt(HERE / "data" / "raw" / "he_imagealignment.csv", delimiter=","))
cx, cy = (df.px + 0.5) * 100 / 0.2125, (df.py + 0.5) * 100 / 0.2125          # patch centre, Xenium px
hc, hr, _ = M_inv @ np.vstack([cx, cy, np.ones(len(df))])                     # -> H&E px
lv = 4
thumb = tifffile.TiffFile(HERE / "data" / "raw" / "he_image.ome.tif").series[0].levels[lv].asarray()
down = 2 ** lv
pad = 15
xlim = (hc.min() / down - pad, hc.max() / down + pad)
ylim = (hr.max() / down + pad, hr.min() / down - pad)

show = [("MLANA", "melanocytic marker"), ("CD8A", "CD8 T-cell marker")]
fig, ax = plt.subplots(len(show), 4, figsize=(15, 8.6 * len(show)))
test_mask = ~df.border.values
for i, (g, lab) in enumerate(show):
    gi = GENES.index(g)
    lo, hi = np.percentile(Y[:, gi], [2, 98])
    ax[i, 0].imshow(thumb); ax[i, 0].set_title("H&E (input)", fontsize=12)
    panels = [("measured by Xenium", Y[:, gi], None),
              ("predicted: skin_ssl", oof["skin_ssl"][:, gi], test_mask),
              ("predicted: colour only", oof["colour"][:, gi], test_mask)]
    for j, (t, v, m) in enumerate(panels, start=1):
        m = np.ones(len(df), bool) if m is None else m
        ax[i, j].imshow(thumb, alpha=0.25)
        sc = ax[i, j].scatter(hc[m] / down, hr[m] / down, c=v[m], s=7, marker="s", cmap="magma", vmin=lo, vmax=hi)
        r = "" if j == 1 else f"\nr = {pearsonr(v[m], Y[m, gi])[0]:.2f}"
        ax[i, j].set_title(f"{t}{r}", fontsize=12)
    for a in ax[i]:
        a.set_xlim(*xlim); a.set_ylim(*ylim); a.axis("off")
    ax[i, 0].text(-0.08, 0.5, f"{g}\n({lab})", transform=ax[i, 0].transAxes, rotation=90,
                  ha="center", va="center", fontsize=14, weight="bold")
    fig.colorbar(sc, ax=ax[i, :], shrink=0.6, label=f"{g}: log expression")
fig.suptitle("Virtual IHC on the real melanoma: each square = one 100 µm patch.\n"
             "Predictions only on blocks the model never trained on (white lines = excluded borders).",
             fontsize=13)
fig.savefig(FIG / "08e_virtual_ihc_map.png", dpi=110, bbox_inches="tight")
print("\nsaved figures 08e_gene_prediction.png, 08e_virtual_ihc_map.png")
