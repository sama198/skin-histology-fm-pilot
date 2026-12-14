"""
Step 8d - Pass every Xenium H&E patch through the SAME frozen encoders as the pilot.

Encoders (identical to 04_extract_embeddings.py):
  random    : ResNet-18 with random weights        ("knows nothing")
  imagenet  : ResNet-18 trained on everyday photos
  skin_ssl  : ImageNet + our SimCLR on skin tiles   (our mini foundation model)
Control:
  colour    : 24 numbers about colour only (mean/std/histogram of RGB + HSV).
              If this does as well as the encoders, the model is just reading colour
              (e.g. melanin, stain intensity), not tissue structure.

Output: data/embeddings/<name>.npy  (rows in the same order as data/patches.csv)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torchvision
from torchvision import transforms
from PIL import Image

HERE = Path(__file__).resolve().parent
CKPT = HERE.parent / "results" / "checkpoints" / "resnet18_skin_simclr.pt"
OUT = HERE / "data" / "embeddings"
OUT.mkdir(parents=True, exist_ok=True)

clean = transforms.Compose([            # exactly the pilot's preprocessing
    transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def load_model(name):
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if name == "imagenet" else None)
    m.fc = nn.Identity()
    if name == "skin_ssl":
        m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    return m.eval()

def colour_features(img):
    a = np.asarray(img.resize((224, 224))).reshape(-1, 3) / 255.0
    hsv = np.asarray(img.resize((224, 224)).convert("HSV")).reshape(-1, 3) / 255.0
    feats = [a.mean(0), a.std(0), hsv.mean(0), hsv.std(0)]
    feats += [np.histogram(hsv[:, 0], bins=6, range=(0, 1))[0] / len(hsv),
              np.histogram(hsv[:, 2], bins=6, range=(0, 1))[0] / len(hsv)]
    return np.concatenate(feats)

def main():
    df = pd.read_csv(HERE / "data" / "patches.csv")
    imgs = [Image.open(p).convert("RGB") for p in df.path]
    np.save(OUT / "colour.npy", np.stack([colour_features(i) for i in imgs]))
    print("colour   ", (len(imgs), 24))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x = torch.stack([clean(i) for i in imgs])
    for name in ["random", "imagenet", "skin_ssl"]:
        torch.manual_seed(0)                         # same random net every run
        model = load_model(name).to(device)
        with torch.no_grad():
            E = torch.cat([model(x[i:i + 128].to(device)).cpu() for i in range(0, len(x), 128)]).numpy()
        np.save(OUT / f"{name}.npy", E)
        print(f"{name:9s}", E.shape)

if __name__ == "__main__":
    main()
