"""
STEP 2 · Prepare the data subsets.

We make 3 lists of tiles (CSV files):
  A) pretrain_unlabeled.csv : Train tiles WITHOUT labels   -> for SimCLR (Step 3)
  B) probe_train.csv        : K tiles per class from Train -> to train the linear probe (Step 5)
  C) probe_test.csv         : K tiles per class from Test  -> to evaluate (Step 5)

GOLDEN RULE: nothing from Test is used for training (not even without labels).

Run (from the repository root):
    python 02_make_subsets.py
"""
from pathlib import Path
import pandas as pd

# --- Block 1: parameters (you can change them) ---
N_PRETRAIN = 20_000   # unlabelled tiles for SimCLR (few, so that it trains on a laptop)
K_TRAIN = 500         # tiles per class to train the linear probe
K_TEST = 300          # tiles per class for the test
SEED = 42             # fixed seed = same result every time (reproducible)

# --- Block 2: paths and table ---
HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "data" / "extracted"
SPLITS_DIR = HERE / "results" / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_ROOT / "data" / "tiles-v2.csv", index_col=0)
df["path"] = df["file"].map(lambda f: str(DATA_ROOT / f))
df = df[["path", "class", "class_int", "set", "case"]]   # only the columns we will use

# We use the splits of the paper: they are already separated BY PATIENT (checked in Step 1)
train = df[df["set"] == "Train"]
test = df[df["set"] == "Test"]
print(f"Train: {len(train):,} tiles | Test: {len(test):,} tiles\n")

# --- Block 3: A) pretraining WITHOUT labels ---
# Random sample of Train. We save ONLY the path: SimCLR never sees the class.
pre = train.sample(n=min(N_PRETRAIN, len(train)), random_state=SEED)
pre[["path"]].to_csv(SPLITS_DIR / "pretrain_unlabeled.csv", index=False)


# --- Block 4: B) and C) class-balanced subsets ---
# Balanced = the same number of tiles for each class, so that the accuracy
# is not dominated by the large classes (such as dermis).
def k_per_class(d, k):
    # 1) shuffle all rows   2) keep the first k of each class
    # (a class with fewer than k tiles keeps all of them)
    return d.sample(frac=1, random_state=SEED).groupby("class").head(k)


probe_train = k_per_class(train, K_TRAIN)
probe_test = k_per_class(test, K_TEST)
probe_train.to_csv(SPLITS_DIR / "probe_train.csv", index=False)
probe_test.to_csv(SPLITS_DIR / "probe_test.csv", index=False)

# --- Block 5: checks ---
print(f"A) Pretraining (no labels): {len(pre):,} tiles")
print(f"B) Probe train: {len(probe_train):,} tiles")
print(f"C) Probe test : {len(probe_test):,} tiles\n")

print("Tiles per class in probe_test (a class with < K simply had no more):")
print(probe_test["class"].value_counts().sort_index().to_string(), "\n")

# Did any test patient slip into training?
leak = set(test["case"]) & (set(pre["case"]) | set(probe_train["case"]))
print(f"Test patients that appear in training: {len(leak)}  (0 = correct ✅)")
print("\nSaved in:", SPLITS_DIR)
