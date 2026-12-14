"""
Step 8l - Can we learn HOW MUCH of a gene there is inside the tumour?
1. Is there something to learn?  spread of the gene inside tumour, and the best possible r (counting noise)
2. Does it help to train the gene head on tumour patches only?
Fairer tumour definition than 08k: the gene being tested is NOT used to choose its own tumour patches
(choosing patches by high SOX10 squeezes the SOX10 range and lowers r artificially).
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
H = Path(__file__).resolve().parent; x = pd.read_csv(H / "data/patches.csv")
G = ["SOX10", "MLANA", "PRAME", "MITF", "DCT", "CD3E", "CD8A"]; MARK = ["SOX10", "MLANA", "PRAME"]
C, T = x[G].values.astype(int), x.total_counts.values
lg = lambda c, t: np.log1p(c / t[:, None] * 1e4)
Y = lg(C, T); rng = np.random.default_rng(0)
r = lambda a, b: np.corrcoef(a, b)[0, 1]
L = lambda t: np.load(H / f"data/embeddings_ft/resnet18_{t}.npz")["xen"]
halves = []
for _ in range(20):
    h = rng.binomial(C, .5); halves.append((lg(h, T / 2), lg(C - h, T / 2)))
def fit(E, tr, te, j):
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13))).fit(E[tr], Y[tr, j]).predict(E[te])
rows = []
for j, g in enumerate(G):
    s = Y[:, [G.index(m) for m in MARK if m != g]].mean(1); tum = s > np.median(s)
    for b in range(4):
        tr, te = ((x.block != b) & ~x.border).values, ((x.block == b) & ~x.border).values
        k = te & tum
        if k.sum() < 40: continue
        half = np.clip(np.mean([r(a[k, j], c[k, j]) for a, c in halves]), 0, 1)
        E = L(f"multitask_fold{b}")
        rows.append(dict(gene=g, block=b, n=k.sum(), sd_whole=Y[te, j].std(), sd_tumour=Y[k, j].std(),
            ceiling=np.sqrt(2 * half / (1 + half)), r_train_all=r(fit(E, tr, k, j), Y[k, j]),
            r_train_tumour=r(fit(E, tr & tum, k, j), Y[k, j]),
            r_frozen_tumour=r(fit(L("skin_simclr"), tr & tum, k, j), Y[k, j])))
d = pd.DataFrame(rows); d.to_csv(H.parent / "results/omics_train_inside_tumour.csv", index=False)
print(d.drop(columns="block").groupby("gene").mean().loc[G].round(2).to_string())
print(d.pivot(index="gene", columns="block", values="r_train_tumour").loc[G].round(2).to_string())
