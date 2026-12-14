"""
STEP 1 · Explore the data BEFORE training anything.

Questions we answer:
  1. How many tiles are there in total?
  2. How many per class and per split (Train / Validation / Test)?
  3. How many patients (cases)? Does any appear in two splits?  -> "data leakage"
  4. Are all the images on disk?
  5. What does a tile of each class look like?

Run (from the repository root):
    python 01_explore_data.py
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")            # draw without opening windows; we save PNG files
import matplotlib.pyplot as plt
from PIL import Image

# --- Block 1: paths ---
HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data" / "extracted"                              # where the zip was extracted
CSV = DATA_ROOT / "data" / "tiles-v2.csv"
FIG_DIR = HERE / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# --- Block 2: read the tile table (1 row = 1 tile) ---
df = pd.read_csv(CSV, index_col=0)
df["path"] = df["file"].map(lambda f: str(DATA_ROOT / f))           # full path of each image
# short, readable name: "tumor_skin_melanoma_melanoma" -> "TUMOUR melanoma"
df["short"] = df.apply(
    lambda r: ("TUMOUR " if r["malignicy"] == "tumor" else "") + r["subentity"], axis=1
)
print(f"1) Total tiles: {len(df):,}\n")

# --- Block 3: tiles per class and split ---
table = df.pivot_table(index="short", columns="set", values="file",
                       aggfunc="count", fill_value=0)[["Train", "Validation", "Test"]]
table["TOTAL"] = table.sum(axis=1)
print("2) Tiles per class and split:")
print(table.sort_values("TOTAL", ascending=False), "\n")

# --- Block 4: patients and data leakage ---
# If the same patient were in both Train and Test, the model could "recognise the patient"
# and the accuracy would be inflated. That is data leakage.
print("3) Patients (cases) per split:", df.groupby("set")["case"].nunique().to_dict())
splits_per_patient = df.groupby("case")["set"].nunique()
leaks = int((splits_per_patient > 1).sum())
print(f"   Patients in more than one split: {leaks}  (0 = no leakage ✅)\n")

# --- Block 5: do all the images exist? ---
missing = int((~df["path"].map(lambda p: Path(p).exists())).sum())
print(f"4) Images missing on disk: {missing}  (should be 0)\n")

# --- Block 6: figure A = bars with the number of tiles per class ---
order = table.sort_values("TOTAL").index
colours = ["#c0392b" if s.startswith("TUMOUR") else "#7f8c8d" for s in order]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(order, table.loc[order, "TOTAL"], color=colours)
ax.set_xlabel("Number of tiles")
ax.set_title("Tiles per class (red = tumour)")
plt.tight_layout()
out_a = FIG_DIR / "01a_tiles_per_class.png"
plt.savefig(out_a, dpi=110)
plt.close()

# --- Block 7: figure B = mosaic with one example tile per class ---
classes = sorted(df["short"].unique())
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
for ax, c in zip(axes.ravel(), classes):
    p = df[df["short"] == c].sample(1, random_state=0)["path"].iloc[0]
    ax.imshow(Image.open(p))
    ax.set_title(c, fontsize=11, color="#c0392b" if c.startswith("TUMOUR") else "black")
    ax.axis("off")
plt.tight_layout()
out_b = FIG_DIR / "01b_examples_per_class.png"
plt.savefig(out_b, dpi=100)
plt.close()

print("5) Figures saved:")
print("  ", out_a)
print("  ", out_b)
