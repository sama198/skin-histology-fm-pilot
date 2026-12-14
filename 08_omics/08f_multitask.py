"""
Step 8f - Mini "genes inside training": unlock the encoder and train TWO goals at once.

                  ┌─> diagnosis head (16 skin classes)  <- Kriegsmann tiles   (cross-entropy)
  H&E -> encoder ─┤
   (layer4 open)  └─> gene head (19 genes)              <- Xenium patches     (mean squared error)

  loss = W_DIAG * diagnosis error + W_GENE * gene error   (--w_diag, --w_gene)

Start: our skin_ssl encoder. Only the LAST block (layer4) learns; the rest stays frozen,
because we have little data (1,536 gene patches) and don't want to overfit.

Honest evaluation, for each of the 4 spatial folds:
  genes     : refit the same ridge as 08e on the NEW fingerprints, test on the unseen block
  diagnosis : same linear probe as step 5 on the NEW fingerprints (Kriegsmann test patients)
Compared with the frozen skin_ssl (08e: genes, step 5: diagnosis bal. acc 0.849).

Run (from 08_omics/):
  quick test : python 08f_multitask.py --steps 10 --folds 0 --quick
  full       : python 08f_multitask.py
"""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--w_diag", type=float, default=1.0, help="weight of the diagnosis loss (0 = genes only)")
ap.add_argument("--w_gene", type=float, default=1.0, help="weight of the gene loss (0 = diagnosis only)")
ap.add_argument("--tag", type=str, default="multitask")
ap.add_argument("--folds", type=str, default="0,1,2,3")
ap.add_argument("--resume", action="store_true", help="reuse saved fold models, train only missing ones")
ap.add_argument("--quick", action="store_true", help="tiny eval, just to test the code")
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CKPT = ROOT / "results" / "checkpoints" / "resnet18_skin_simclr.pt"
OUT = ROOT / "results"
torch.manual_seed(0); np.random.seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"

GENES = ["SOX10", "MLANA", "PRAME", "MITF", "DCT", "CD3E", "CD8A", "CD4", "PDCD1", "LAG3",
         "HAVCR2", "TOX", "CD68", "CD163", "MS4A1", "PDGFRA", "PECAM1", "MKI67", "TOP2A"]
NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
clean = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(), NORM])
aug = transforms.Compose([                      # light: tissue can be flipped/rotated, stain varies a bit
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
    transforms.ColorJitter(0.1, 0.1, 0.05, 0.02), transforms.ToTensor(), NORM])

class Tiles(Dataset):
    def __init__(self, paths, labels, tf): self.p, self.y, self.tf = list(paths), list(labels), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]

def forever(loader):
    while True:
        for b in loader: yield b

@torch.no_grad()
def embed(model, paths, bs=128):
    dl = DataLoader(Tiles(paths, [0] * len(paths), clean), batch_size=bs, num_workers=4)
    return torch.cat([model(x.to(device)).cpu() for x, _ in dl]).numpy()

def main():
    # ---------------- data ----------------
    kr_tr = pd.read_csv(ROOT / "results" / "splits" / "probe_train.csv")
    kr_te = pd.read_csv(ROOT / "results" / "splits" / "probe_test.csv")
    xen = pd.read_csv(HERE / "data" / "patches.csv")
    Y = np.log1p(xen[GENES].values / xen.total_counts.values[:, None] * 1e4).astype(np.float32)
    xen_imgs = [Image.open(p).convert("RGB") for p in xen.path]
    if args.quick:
        kr_tr, kr_te = kr_tr.sample(256, random_state=0), kr_te.sample(256, random_state=0)

    frozen = pd.read_csv(OUT / "omics_gene_r.csv")
    frozen = frozen[frozen.encoder == "skin_ssl"]

    rows = []
    for fold in [int(f) for f in args.folds.split(",")]:
        t0 = time.time()
        tr = ((xen.block != fold) & ~xen.border).values
        te = ((xen.block == fold) & ~xen.border).values
        mu, sd = Y[tr].mean(0), Y[tr].std(0) + 1e-6
        Yz = torch.tensor((Y - mu) / sd)                                  # z-score with TRAIN stats only
        tr_idx = np.where(tr)[0]

        # ---------- model: skin_ssl, only layer4 learns ----------
        enc = torchvision.models.resnet18(weights=None); enc.fc = nn.Identity()
        enc.load_state_dict(torch.load(CKPT, map_location="cpu"))
        for n, p in enc.named_parameters():
            p.requires_grad = n.startswith("layer4")
        diag_head, gene_head = nn.Linear(512, 16), nn.Linear(512, len(GENES))
        enc, diag_head, gene_head = enc.to(device), diag_head.to(device), gene_head.to(device)
        opt = torch.optim.AdamW([
            {"params": enc.layer4.parameters(), "lr": 1e-4},
            {"params": list(diag_head.parameters()) + list(gene_head.parameters()), "lr": 1e-3}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        kr_iter = forever(DataLoader(Tiles(kr_tr.path, kr_tr.class_int, aug), batch_size=64,
                                     shuffle=True, num_workers=4, drop_last=True, persistent_workers=True))

        # ---------- training loop ----------
        ckpt = OUT / "checkpoints" / f"resnet18_{args.tag}_fold{fold}.pt"
        done = args.resume and ckpt.exists()
        if done:
            enc.load_state_dict(torch.load(ckpt, map_location="cpu"))
            print(f"fold {fold}: reusing {ckpt.name}", flush=True)
        for step in range(0 if done else args.steps):
            enc.eval(); enc.layer4.train()                                # frozen BatchNorm except in layer4
            xk, yk = next(kr_iter)
            b = np.random.choice(tr_idx, 64)
            xg = torch.stack([aug(xen_imgs[i]) for i in b])
            f = enc(torch.cat([xk, xg]).to(device))
            loss_d = F.cross_entropy(diag_head(f[:64]), yk.to(device))
            loss_g = F.mse_loss(gene_head(f[64:]), Yz[b].to(device))
            loss = args.w_diag * loss_d + args.w_gene * loss_g
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if step % 100 == 0 or step == args.steps - 1:
                print(f"fold {fold} step {step:4d}  diagnosis {loss_d.item():.3f}  genes {loss_g.item():.3f}", flush=True)

        # ---------- evaluation with the NEW fingerprints ----------
        enc.eval()
        E = embed(enc, xen.path)
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True))
        P = ridge.fit(E[tr], Y[tr]).predict(E[te])
        for gi, g in enumerate(GENES):
            rows.append(dict(fold=fold, gene=g, r_multitask=pearsonr(P[:, gi], Y[te, gi])[0],
                             r_frozen=frozen[(frozen.block == fold) & (frozen.gene == g)].r.iloc[0]))
        Etr, Ete = embed(enc, kr_tr.path), embed(enc, kr_te.path)
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        bal = balanced_accuracy_score(kr_te.class_int, probe.fit(Etr, kr_tr.class_int).predict(Ete))
        rows.append(dict(fold=fold, gene="DIAGNOSIS bal_acc", r_multitask=bal, r_frozen=0.849))
        torch.save(enc.state_dict(), OUT / "checkpoints" / f"resnet18_{args.tag}_fold{fold}.pt")
        d = pd.DataFrame(rows); d = d[d.fold == fold]
        mel = d[d.gene.isin(GENES[:5])]
        print(f"fold {fold}: melanocytic r frozen {mel.r_frozen.mean():.3f} -> multitask {mel.r_multitask.mean():.3f} | "
              f"diagnosis bal_acc {bal:.3f} (frozen 0.849) | {time.time() - t0:.0f} s\n", flush=True)

    res = pd.DataFrame(rows)
    if not args.quick:
        res.to_csv(OUT / f"omics_{args.tag}.csv", index=False)
    print(res.groupby("gene")[["r_frozen", "r_multitask"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
