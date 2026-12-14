"""
STEP 0 · Check that the environment works.

Run (from the repository root):
    python 00_check_env.py
"""

# --- Block 1: are the libraries installed? ---
import platform
import torch         # the engine: tensors and neural networks
import torchvision   # provides the ResNet-18 already trained on ImageNet

print("Python     :", platform.python_version())
print("PyTorch    :", torch.__version__)

# --- Block 2: which compute device do we use? ---
# mps = the GPU of an Apple Silicon Mac. If it is missing, use the CPU (slower).
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Device     :", device)

# --- Block 3: load the ImageNet ResNet-18 ---
model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
model.fc = torch.nn.Identity()   # remove the last layer (the 1000 ImageNet classes)
model = model.to(device).eval()  # keep only the "feature extractor"

# --- Block 4: test with 4 fake images ---
# Shape: (4 images, 3 RGB colours, 224 high, 224 wide)
x = torch.randn(4, 3, 224, 224, device=device)
with torch.no_grad():            # only look, do not learn
    emb = model(x)

print("Embedding  :", tuple(emb.shape), "-> 4 images, 512 numbers each ✅")
