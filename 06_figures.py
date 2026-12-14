"""
STEP 6 · FIGURES to understand (and show) the linear probe results.

  06a  Accuracy vs number of labels        (which model is best, and when is the gap largest?)
  06b  Change in F1 per class              (which tissues improve / get worse with skin_ssl?)
  06c  Confusion matrix of skin_ssl        (what is each tissue confused with?)
  06d  2D map of the embeddings (t-SNE)    (do the tumours group together?)

Run (from the repository root), AFTER Step 5:
    python 06_figures.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"
EMB = RES / "embeddings"

# Colours (colour-blind-checked palette; each model also has its own marker)
COL = {"skin_ssl": "#257de0", "imagenet": "#f47230", "random": "#00b894"}
MARK = {"skin_ssl": "D", "imagenet": "o", "random": "s"}
POS, NEG, GRID, TXT = "#257de0", "#ec4647", "#e6e6e6", "#333333"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": TXT,
                     "xtick.color": TXT, "ytick.color": TXT, "font.size": 10})

classes = (pd.read_csv(RES / "splits" / "probe_train.csv")[["class_int", "class"]]
           .drop_duplicates().sort_values("class_int"))
NAMES = [c.split("_")[-1] for c in classes["class"]]


# -----------------------------------------------------------------------------
# 06a · Accuracy vs labels per class
# -----------------------------------------------------------------------------
def fig_label_efficiency():
    df = pd.read_csv(RES / "probe_results.csv")
    ks = ["5", "20", "100", "all"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for name in ["skin_ssl", "imagenet", "random"]:
        g = df[df.model == name].groupby("k")["bal_acc"]
        m, s = g.mean().reindex(ks), g.std().reindex(ks).fillna(0)
        ax.errorbar(range(4), m, yerr=s, color=COL[name], marker=MARK[name], ms=8,
                    lw=2, capsize=3)
        nudge = {"skin_ssl": 0.025, "imagenet": -0.025, "random": 0}[name]
        ax.text(3.12, m.iloc[-1] + nudge, f"{name}  {m.iloc[-1]:.2f}", va="center", color=TXT)
        if name != "random":
            ax.text(0, m.iloc[0] + (0.035 if name == "skin_ssl" else -0.06),
                    f"{m.iloc[0]:.2f}", ha="center", color=TXT)
    ax.set_xticks(range(4), ks); ax.set_xlim(-0.3, 3.9); ax.set_ylim(0, 1)
    ax.set_xlabel("Labels per class used to train the classifier")
    ax.set_ylabel("Balanced accuracy (test)")
    ax.set_title("skin_ssl scores highest throughout, with the largest gain at few labels", loc="left")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "06a_accuracy_vs_labels.png", dpi=130); plt.close(fig)


# -----------------------------------------------------------------------------
# 06b · Change in F1 per class (skin_ssl − imagenet)
# -----------------------------------------------------------------------------
def fig_per_class():
    pc = pd.read_csv(RES / "probe_per_class_f1.csv", index_col=0)
    d = pc["skin_ssl - imagenet"].sort_values()
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.barh(d.index, d.values, color=[POS if v >= 0 else NEG for v in d.values],
            height=0.7, edgecolor="white", linewidth=2)
    for i, (cls, v) in enumerate(d.items()):
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", color=TXT, fontsize=9)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlim(-0.08, 0.13)
    ax.set_xlabel("Change in F1 from imagenet to skin_ssl (all labels)")
    ax.set_title("Tumours bcc, sqcc and melanoma improve clearly", loc="left")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(FIG / "06b_change_per_class.png", dpi=130); plt.close(fig)


# -----------------------------------------------------------------------------
# 06c · Confusion matrix (skin_ssl, all labels)
# -----------------------------------------------------------------------------
def fig_confusion():
    d = np.load(EMB / "skin_ssl.npz")
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    pred = probe.fit(d["X_train"], d["y_train"]).predict(d["X_test"])
    cm = confusion_matrix(d["y_test"], pred, normalize="true")   # each row sums to 1
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                        fontsize=7, color="white" if cm[i, j] > 0.5 else TXT)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=60, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xlabel("Model prediction"); ax.set_ylabel("True tissue")
    ax.set_title("skin_ssl: what is each tissue confused with? (row = 100%)", loc="left")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Fraction of the row")
    fig.tight_layout(); fig.savefig(FIG / "06c_confusion_skin_ssl.png", dpi=130); plt.close(fig)
    return cm


# -----------------------------------------------------------------------------
# 06d · 2D map of the test embeddings (t-SNE): imagenet vs skin_ssl
# -----------------------------------------------------------------------------
def fig_tsne():
    focus = {"melanoma": "#257de0", "naevus": "#f47230", "bcc": "#00b894", "sqcc": "#f2a600"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, name in zip(axes, ["imagenet", "skin_ssl"]):
        d = np.load(EMB / f"{name}.npz")
        X = StandardScaler().fit_transform(d["X_test"])
        X = PCA(50, random_state=0).fit_transform(X)
        Y = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(X)
        y = np.array([NAMES[i] for i in d["y_test"]])
        other = ~np.isin(y, list(focus))
        ax.scatter(*Y[other].T, s=4, color="#d0d0d0", label="other 12 tissues", lw=0)
        for cls, c in focus.items():
            m = y == cls
            ax.scatter(*Y[m].T, s=7, color=c, label=cls, lw=0)
        ax.set_title(name, loc="left", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                   markerscale=3)
    fig.suptitle("2D map of the test embeddings (each point = 1 tile). Melanoma, naevus, bcc and sqcc in colour.",
                 x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "06d_tsne_map.png", dpi=130); plt.close(fig)


def main():
    fig_label_efficiency(); print("06a ok")
    fig_per_class();        print("06b ok")
    cm = fig_confusion();   print("06c ok")
    # The 6 most frequent confusions (off the diagonal)
    off = [(cm[i, j], NAMES[i], NAMES[j]) for i in range(len(NAMES))
           for j in range(len(NAMES)) if i != j]
    print("   Most frequent confusions (true -> predicted):")
    for v, a, b in sorted(off, reverse=True)[:6]:
        print(f"     {a:15s} -> {b:15s} {v:.0%}")
    fig_tsne();             print("06d ok")
    print("Done ✅  Figures in", FIG)


if __name__ == "__main__":
    main()
