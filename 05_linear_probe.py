"""
STEP 5 · LINEAR PROBE: which embeddings are most useful for recognising tissue?

Idea:
  - The 3 models are frozen; we already have their 512-number embeddings (Step 4).
  - On top of each we train the SIMPLEST possible classifier:
    a logistic regression (a single linear layer: 512 numbers -> 16 classes).
  - The classifier is identical for all 3 -> the only difference is embedding quality.
  - We repeat it with FEW labels (5, 20, 100 per class) = the realistic scenario in pathology.

Metrics (because "elastosis" has far fewer tiles than the other classes):
  - balanced accuracy = mean of the accuracy of each class (every class weighs the same)
  - macro F1          = mean of the F1 of each class

Run (from the repository root):
    python 05_linear_probe.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score

# =============================================================================
# Block 1 · Parameters and paths
# =============================================================================
MODELS = ["random", "imagenet", "skin_ssl"]
K_LIST = [5, 20, 100, "all"]      # labels per class
REPEATS = 5                        # with few labels, repeat with 5 different draws
HERE = Path(__file__).resolve().parent
EMB_DIR = HERE / "results" / "embeddings"
FIG_DIR = HERE / "results" / "figures"
OUT_CSV = HERE / "results" / "probe_results.csv"

classes = (pd.read_csv(HERE / "results" / "splits" / "probe_train.csv")
           [["class_int", "class"]].drop_duplicates().sort_values("class_int"))
CLASS_NAMES = [c.split("_")[-1] for c in classes["class"]]   # short name: "melanoma", "dermis"...


# =============================================================================
# Block 2 · The linear classifier (the same for all 3 models)
# =============================================================================
def make_probe():
    # StandardScaler: puts each of the 512 numbers on the same scale (mean 0, SD 1)
    # LogisticRegression: 512 numbers -> 16 probabilities (one per class)
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=3000))


# =============================================================================
# Block 3 · Choose k tiles per class from the training set
# =============================================================================
def pick_k_per_class(y, k, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        idx.extend(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return np.array(idx)


# =============================================================================
# Block 4 · Loop: 3 models × several k × several draws
# =============================================================================
def main():
    rows, per_class = [], {}
    for name in MODELS:
        d = np.load(EMB_DIR / f"{name}.npz")
        X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]

        for k in K_LIST:
            seeds = [0] if k == "all" else range(REPEATS)
            for seed in seeds:
                idx = np.arange(len(y_tr)) if k == "all" else pick_k_per_class(y_tr, k, seed)
                probe = make_probe().fit(X_tr[idx], y_tr[idx])     # learns ONLY from train
                pred = probe.predict(X_te)                          # exam on the test set
                rows.append({"model": name, "k": str(k), "seed": seed,
                             "n_train": len(idx),
                             "bal_acc": balanced_accuracy_score(y_te, pred),
                             "macro_f1": f1_score(y_te, pred, average="macro")})
                if k == "all":
                    per_class[name] = f1_score(y_te, pred, average=None)
            last = [r for r in rows if r["model"] == name and r["k"] == str(k)]
            print(f"{name:9s} k={str(k):>3s}  bal_acc = {np.mean([r['bal_acc'] for r in last]):.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # ---- Summary table: mean ± deviation between draws ----
    summ = (df.groupby(["k", "model"])[["bal_acc", "macro_f1"]]
              .agg(["mean", "std"]).round(3))
    print("\n=== SUMMARY (mean ± SD over 5 draws; 'all' = a single run) ===")
    for k in map(str, K_LIST):
        print(f"\nk = {k} labels per class")
        for name in MODELS:
            m = summ.loc[(k, name)]
            sd = "" if k == "all" else f" ± {m[('bal_acc', 'std')]:.3f}"
            print(f"   {name:9s} balanced acc = {m[('bal_acc', 'mean')]:.3f}{sd}"
                  f"   macro F1 = {m[('macro_f1', 'mean')]:.3f}")

    # ---- F1 per class (all labels) ----
    pc = pd.DataFrame(per_class, index=CLASS_NAMES).round(3)
    pc["skin_ssl - imagenet"] = (pc["skin_ssl"] - pc["imagenet"]).round(3)
    pc.to_csv(HERE / "results" / "probe_per_class_f1.csv")
    print("\n=== F1 per class (all labels) ===")
    print(pc.sort_values("skin_ssl - imagenet").to_string())

    # ---- Figure: accuracy vs number of labels ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.5, 4.2))
    xs = list(range(len(K_LIST)))
    for name, style in zip(MODELS, ["s:", "o--", "D-"]):
        means = [summ.loc[(str(k), name)][("bal_acc", "mean")] for k in K_LIST]
        stds = [0 if k == "all" else summ.loc[(str(k), name)][("bal_acc", "std")] for k in K_LIST]
        plt.errorbar(xs, means, yerr=stds, fmt=style, capsize=3, label=name)
    plt.xticks(xs, [str(k) for k in K_LIST])
    plt.xlabel("Labels per class"); plt.ylabel("Balanced accuracy (test)")
    plt.title("Linear probe: which embeddings are most useful?")
    plt.ylim(0, 1); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / "05_linear_probe.png", dpi=110); plt.close()
    print("\nDone ✅  Results in", OUT_CSV, "and figure 05_linear_probe.png")


if __name__ == "__main__":
    main()
