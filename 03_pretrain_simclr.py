"""
STEP 3 · SimCLR PRETRAINING  <- the heart of the project

Idea:
  - Start from an ImageNet ResNet-18 (it knows photos, not skin).
  - Continue training it on 20,000 skin tiles WITHOUT labels.
  - Task: recognise that two altered versions of the SAME tile are "the same thing".
  - Save the model at the end: this is our "skin_ssl".

Run (from the repository root):
    quick test :  python 03_pretrain_simclr.py --epochs 1 --limit 512
    full       :  python 03_pretrain_simclr.py
"""
import argparse, json, random, time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# Block 1 · Parameters and paths
# =============================================================================
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)        # how many times it sees the 20,000 tiles
ap.add_argument("--batch_size", type=int, default=128)   # tiles per batch (more = more "rivals")
ap.add_argument("--lr", type=float, default=3e-4)        # learning rate (low: do not forget ImageNet)
ap.add_argument("--temperature", type=float, default=0.2)
ap.add_argument("--limit", type=int, default=0, help="use only N tiles (for testing)")
ap.add_argument("--workers", type=int, default=6)        # processes that read images in parallel
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "results" / "splits"
CKPT_DIR = HERE / "results" / "checkpoints"
FIG_DIR = HERE / "results" / "figures"
for d in (CKPT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# =============================================================================
# Block 2 · Augmentations: how we "alter" each tile
# =============================================================================
class RandomRotate90:
    """Rotate by 90°, 180° or 270° (a slide has no 'up')."""
    def __call__(self, img):
        return img.rotate(random.choice([90, 180, 270]))


augment = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.4, 1.0)),       # cut out a piece and enlarge it
    transforms.RandomHorizontalFlip(),                          # horizontal mirror
    transforms.RandomVerticalFlip(),                            # vertical mirror
    transforms.RandomApply([RandomRotate90()], p=0.5),          # rotate
    transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.2, 0.03)], p=0.8),  # GENTLE colour (staining)
    transforms.RandomApply([transforms.GaussianBlur(9, sigma=(0.1, 1.5))], p=0.3), # blur (scanner)
    # NO greyscale: in H&E, colour is chemistry (purple = nucleus, pink = cytoplasm)
])
to_tensor = transforms.Compose([
    transforms.ToTensor(),                                      # image -> numbers
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),          # same scale as ImageNet
])


# =============================================================================
# Block 3 · Dataset: each tile gives TWO versions (view A and view B)
# =============================================================================
class PairDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return to_tensor(augment(img)), to_tensor(augment(img))   # two different random draws


# =============================================================================
# Block 4 · Model: ResNet-18 (backbone) + projection head
# =============================================================================
class SimCLRModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.backbone.fc = nn.Identity()            # remove the 1000-class layer -> 512 numbers
        self.proj_head = nn.Sequential(             # 512 -> 128, ONLY for the loss (discarded later)
            nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)
        )

    def forward(self, x):
        return self.proj_head(self.backbone(x))


# =============================================================================
# Block 5 · Contrastive loss (NT-Xent): pull pairs together, push the rest apart
# =============================================================================
def nt_xent_loss(z_a, z_b, temperature):
    n = z_a.shape[0]
    z = F.normalize(torch.cat([z_a, z_b]), dim=1)          # 2n vectors of length 1
    sim = z @ z.T / temperature                            # similarity of everyone with everyone
    sim.fill_diagonal_(float("-inf"))                      # nobody is compared with itself
    partner = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, partner)                   # "can you find your partner among them all?"


# =============================================================================
# Block 6 · Figure: see what the augmentations do to a tile
# =============================================================================
def preview_augmentations(path):
    img = Image.open(path).convert("RGB")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    axes[0].imshow(img); axes[0].set_title("ORIGINAL", fontweight="bold")
    for k, ax in enumerate(axes[1:], 1):
        ax.imshow(augment(img)); ax.set_title(f"version {k}")
    for ax in axes:
        ax.axis("off")
    plt.suptitle("SimCLR must learn that all 5 images are 'the same tissue'")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03a_augmentations.png", dpi=100)
    plt.close()


def plot_loss(history):
    plt.figure(figsize=(6, 4))
    plt.plot([h["epoch"] for h in history], [h["loss"] for h in history], "o-")
    plt.xlabel("Epoch"); plt.ylabel("Loss (NT-Xent)"); plt.title("SimCLR: the loss should go down")
    plt.tight_layout(); plt.savefig(FIG_DIR / "03b_loss_curve.png", dpi=110); plt.close()


# =============================================================================
# Block 7 · Training loop
# =============================================================================
def main():
    random.seed(SEED); torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    paths = pd.read_csv(SPLITS_DIR / "pretrain_unlabeled.csv")["path"].tolist()
    if args.limit:
        paths = paths[: args.limit]
    preview_augmentations(paths[0])

    loader = DataLoader(PairDataset(paths), batch_size=args.batch_size, shuffle=True,
                        drop_last=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    model = SimCLRModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader))

    print(f"Tiles: {len(paths):,} | batches per epoch: {len(loader)} | device: {device}")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for step, (a, b) in enumerate(loader, 1):
            a, b = a.to(device), b.to(device)
            loss = nt_xent_loss(model(a), model(b), args.temperature)  # 1) does it find the pairs?
            opt.zero_grad()                                             # 2) clear old gradients
            loss.backward()                                             # 3) work out how to improve
            opt.step()                                                  # 4) adjust the weights
            sched.step()                                                #    slowly lower the learning rate
            total += loss.item()
            if step % 20 == 0:
                print(f"  epoch {epoch}  batch {step}/{len(loader)}  loss={loss.item():.3f}", flush=True)
        avg = total / len(loader)
        history.append({"epoch": epoch, "loss": round(avg, 4), "seconds": round(time.time() - t0)})
        print(f"Epoch {epoch}: mean loss = {avg:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        # Save ONLY the backbone: the projection head is discarded
        torch.save(model.backbone.state_dict(), CKPT_DIR / "resnet18_skin_simclr.pt")

    (HERE / "results" / "pretrain_history.json").write_text(json.dumps(history, indent=2))
    plot_loss(history)                                                  # it should go DOWN
    print("Done ✅  skin_ssl model saved in", CKPT_DIR / "resnet18_skin_simclr.pt")


if __name__ == "__main__":   # needed on macOS to read with several processes
    main()
