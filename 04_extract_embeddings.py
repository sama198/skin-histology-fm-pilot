"""
STEP 4 · Extract the EMBEDDINGS of the 3 models.

Idea:
  - Each model (random, imagenet, skin_ssl) is FROZEN: it no longer learns.
  - We pass the probe_train and probe_test tiles through it.
  - Each tile comes out as 512 numbers (its "embedding").
  - We save those numbers: in Step 5 a simple classifier will learn from them.

Run (from the repository root):
    quick test :  python 04_extract_embeddings.py --limit 64
    full       :  python 04_extract_embeddings.py
"""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# =============================================================================
# Block 1 · Parameters and paths
# =============================================================================
ap = argparse.ArgumentParser()
ap.add_argument("--batch_size", type=int, default=256)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--limit", type=int, default=0, help="use only N tiles per file (for testing)")
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "results" / "splits"
CKPT = HERE / "results" / "checkpoints" / "resnet18_skin_simclr.pt"
EMB_DIR = HERE / "results" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Block 2 · Transform WITHOUT augmentations (here we do not want to alter anything)
# =============================================================================
clean = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class TileDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return clean(Image.open(self.paths[i]).convert("RGB"))


# =============================================================================
# Block 3 · The 3 models (all are ResNet-18 without the last layer)
# =============================================================================
def load_model(name):
    if name == "random":                                   # random weights: "knows nothing"
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Identity()
    elif name == "imagenet":                               # everyday photos
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        m.fc = nn.Identity()
    elif name == "skin_ssl":                               # imagenet + our SimCLR on skin
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Identity()
        m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return m.eval()                                        # eval() = exam mode, frozen


# =============================================================================
# Block 4 · Pass the tiles through a model and collect the 512 numbers
# =============================================================================
@torch.no_grad()                                           # only look, do not learn
def embed(model, paths, device):
    loader = DataLoader(TileDataset(paths), batch_size=args.batch_size,
                        num_workers=args.workers, shuffle=False)
    out = [model(x.to(device)).cpu() for x in loader]
    return torch.cat(out).numpy()                          # table: n_tiles × 512


# =============================================================================
# Block 5 · Main loop: 3 models × (train, test)
# =============================================================================
def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tr = pd.read_csv(SPLITS_DIR / "probe_train.csv")
    te = pd.read_csv(SPLITS_DIR / "probe_test.csv")
    if args.limit:
        tr, te = tr.head(args.limit), te.head(args.limit)
    print(f"Probe train: {len(tr):,} tiles | Probe test: {len(te):,} tiles | {device}\n")

    for name in ["random", "imagenet", "skin_ssl"]:
        t0 = time.time()
        model = load_model(name).to(device)
        X_tr = embed(model, tr["path"], device)
        X_te = embed(model, te["path"], device)
        np.savez(EMB_DIR / f"{name}.npz",
                 X_train=X_tr, y_train=tr["class_int"].values,
                 X_test=X_te, y_test=te["class_int"].values)
        print(f"{name:9s} -> train {X_tr.shape}  test {X_te.shape}  ({time.time() - t0:.0f} s)", flush=True)

    print("\nDone ✅  Embeddings saved in", EMB_DIR)


if __name__ == "__main__":
    main()
