"""
Step 8h - WHY did the genes not improve the diagnosis? Three checks, no retraining.

  A. Few labels   : frozen vs genes_only encoder with 5 / 20 / 100 labels per class.
                    Both see exactly the same tiles. (diag_only and multitask are NOT used here:
                    they already saw every training label, so the comparison would be unfair.)
  B. Hard pair    : melanoma vs naevus only (the clinically relevant question).
  C. Does the gene signal travel? Learn the genes on the Xenium slide, predict them on the
                    Kriegsmann test tiles (other patients, other scanner). Melanoma and naevus
                    are melanocytic, so their predicted SOX10/MLANA/... should be the highest.

Outputs: results/omics_why_*.csv, results/figures/08h_why_no_diagnosis_gain.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT, RES = HERE.parent, HERE.parent / "results"
CACHE = HERE / "data" / "embeddings_ft"; CACHE.mkdir(exist_ok=True)
MEL5 = ["SOX10", "MLANA", "PRAME", "MITF", "DCT"]
NAEVUS, MELANOMA = 1, 12
REPEATS = 10
clean = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Tiles(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return clean(Image.open(self.p[i]).convert("RGB"))


@torch.no_grad()
def embed(ckpt, sets):
    """Fingerprints of every image set for one encoder, saved so we compute them only once."""
    f = CACHE / f"{ckpt}.npz"
    if f.exists():
        return dict(np.load(f))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = torchvision.models.resnet18(weights=None); m.fc = nn.Identity()
    m.load_state_dict(torch.load(RES / "checkpoints" / f"{ckpt}.pt", map_location="cpu"))
    m = m.eval().to(dev)
    out = {k: torch.cat([m(x.to(dev)).cpu() for x in DataLoader(Tiles(p), batch_size=128, num_workers=4)]).numpy()
           for k, p in sets.items()}
    np.savez(f, **out); print("embedded", ckpt, flush=True)
    return out


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def main():
    tr = pd.read_csv(RES / "splits" / "probe_train.csv"); te = pd.read_csv(RES / "splits" / "probe_test.csv")
    xen = pd.read_csv(HERE / "data" / "patches.csv")
    ytr, yte = tr.class_int.values, te.class_int.values
    sets = {"tr": tr.path, "te": te.path, "xen": xen.path}
    enc = {"frozen": [embed("resnet18_skin_simclr", sets)],
           "genes_only": [embed(f"resnet18_genes_only_fold{f}", sets) for f in range(4)]}
    for f in range(4):                                   # saved now, used in 08i
        embed(f"resnet18_multitask_fold{f}", sets)

    # ---------- A + B ----------
    rows = []
    pair_tr, pair_te = np.isin(ytr, [NAEVUS, MELANOMA]), np.isin(yte, [NAEVUS, MELANOMA])
    for k in [5, 20, 100, "all"]:
        for rep in range(1 if k == "all" else REPEATS):
            rng = np.random.default_rng(rep)
            idx = np.arange(len(ytr)) if k == "all" else np.concatenate(
                [rng.choice(np.where(ytr == c)[0], min(k, (ytr == c).sum()), replace=False) for c in np.unique(ytr)])
            pidx = idx[pair_tr[idx]]
            for name, folds in enc.items():
                for f, E in enumerate(folds):
                    bal = balanced_accuracy_score(yte, probe().fit(E["tr"][idx], ytr[idx]).predict(E["te"]))
                    p = probe().fit(E["tr"][pidx], ytr[pidx] == MELANOMA).predict_proba(E["te"][pair_te])[:, 1]
                    rows.append(dict(k=str(k), rep=rep, encoder=name, fold=f, bal_acc=bal,
                                     auc_mel_naevus=roc_auc_score(yte[pair_te] == MELANOMA, p)))
        print("k =", k, "done", flush=True)
    ab = pd.DataFrame(rows); ab.to_csv(RES / "omics_why_few_labels.csv", index=False)
    # paired: same labels drawn, genes_only averaged over its 4 encoders
    m = ab.groupby(["k", "rep", "encoder"])[["bal_acc", "auc_mel_naevus"]].mean().unstack("encoder")
    ks = ["5", "20", "100", "all"]
    print("\nA/B mean over draws\n", m.groupby("k").mean().loc[ks].round(3).to_string())
    for v in ["bal_acc", "auc_mel_naevus"]:
        d = (m[v]["genes_only"] - m[v]["frozen"]).groupby("k")
        print(f"\npaired difference genes_only - frozen, {v}\n",
              pd.DataFrame({"mean": d.mean(), "sd": d.std(), "n_better": d.apply(lambda s: (s > 0).sum()),
                            "n": d.size()}).loc[ks].round(3).to_string())

    # ---------- C ----------
    Y = np.log1p(xen[MEL5].values / xen.total_counts.values[:, None] * 1e4)
    melanocytic = np.isin(yte, [NAEVUS, MELANOMA])
    cls, rowsC = te["class"].str.split("_").str[-1], []
    score = {}
    for name, folds in enc.items():
        s = []
        for f, E in enumerate(folds):
            h = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True))
            p = h.fit(E["xen"], Y).predict(E["te"]).mean(1)
            s.append(p)
            rowsC.append(dict(encoder=name, fold=f, auc_melanocytic_vs_rest=roc_auc_score(melanocytic, p),
                              auc_melanoma_vs_naevus=roc_auc_score(yte[pair_te] == MELANOMA, p[pair_te])))
        score[name] = np.mean(s, 0)
    C = pd.DataFrame(rowsC); C.to_csv(RES / "omics_why_transfer.csv", index=False)
    print("\nC. gene score learnt on Xenium, applied to Kriegsmann (AUROC)\n",
          C.groupby("encoder").mean().drop(columns="fold").round(3).to_string())
    byc = pd.DataFrame({k: pd.Series(v).groupby(cls.values).mean() for k, v in score.items()}).sort_values("genes_only")
    print(byc.round(2).to_string())

    # ---------- figure ----------
    col = {"frozen": "#9aa3b2", "genes_only": "#16a36b"}
    lab = {"frozen": "frozen", "genes_only": "trained with genes"}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for a, v, t in [(ax[0], "bal_acc", "A. Few labels: 16 tissue types"),
                    (ax[1], "auc_mel_naevus", "B. Hard pair: melanoma vs naevus")]:
        for n in enc:
            g = m[v][n].groupby("k"); y, e = g.mean().loc[ks], g.std().loc[ks].fillna(0)
            a.errorbar(range(4), y, yerr=e, marker="o", ms=8, lw=2, capsize=4, color=col[n], label=lab[n])
        a.set_xticks(range(4)); a.set_xticklabels(ks); a.set_xlabel("labels per class")
        a.set_ylim(0.5, 1); a.set_title(t, loc="left", fontsize=13)
        a.set_ylabel("balanced accuracy" if v == "bal_acc" else "AUROC (0.5 = guessing)")
        a.legend(frameon=False, loc="lower right"); a.spines[["top", "right"]].set_visible(False)
    names = byc.index; c = ["#ec4647" if n in ("melanoma", "naevus") else "#c9ced6" for n in names]
    ax[2].barh(range(len(names)), byc.genes_only, color=c)
    ax[2].set_yticks(range(len(names))); ax[2].set_yticklabels(names, fontsize=10)
    ax[2].set_xlabel("predicted melanocytic gene score")
    ax[2].set_title("C. Gene score on OTHER patients\n(red = should be at the top)", loc="left", fontsize=13)
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(RES / "figures" / "08h_why_no_diagnosis_gain.png", dpi=130)
    print("saved figure")


if __name__ == "__main__":
    main()
