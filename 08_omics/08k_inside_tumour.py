"""
Step 8k - Does the melanocytic result survive INSIDE the tumour?
A high r over the whole slide can come just from telling tumour from normal skin.
Tumour patches = SOX10+MLANA+PRAME score above the median (same rule as 08e); blocks with >= 40 of them.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
H = Path(__file__).resolve().parent; x = pd.read_csv(H / "data/patches.csv")
G = ["SOX10", "MLANA", "PRAME", "MITF", "DCT", "CD3E", "CD8A", "CD4"]
Y = np.log1p(x[G].values / x.total_counts.values[:, None] * 1e4); m = Y[:, :3].mean(1); tum = m > np.median(m)
L = lambda t: np.load(H / f"data/embeddings_ft/resnet18_{t}.npz")["xen"]
col = np.load(H / "data/embeddings/colour.npy"); rows = []
for b in range(4):
    tr, te = ((x.block != b) & ~x.border).values, ((x.block == b) & ~x.border).values
    for n, E in [("colour", col), ("frozen", L("skin_simclr")), ("genes_only", L(f"genes_only_fold{b}")), ("multitask", L(f"multitask_fold{b}"))]:
        P = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True)).fit(E[tr], Y[tr]).predict(E[te])
        for w, k in [("whole", np.ones(te.sum(), bool)), ("tumour", tum[te])]:
            if k.sum() >= 40:
                for j, g in enumerate(G):
                    rows.append(dict(block=b, encoder=n, where=w, gene=g, group="melanocytic" if j < 5 else "T cell", r=np.corrcoef(P[k, j], Y[te, j][k])[0, 1]))
d = pd.DataFrame(rows); d.to_csv(H.parent / "results/omics_inside_tumour.csv", index=False)
print(d.groupby(["group", "where", "encoder"]).r.mean().unstack().round(3).to_string())
t = d[d["where"] == "tumour"]
print(t.groupby(["gene", "encoder"]).r.mean().unstack().loc[G].round(2).to_string())
print(t.groupby(["group", "block", "encoder"]).r.mean().unstack().round(2).to_string())
