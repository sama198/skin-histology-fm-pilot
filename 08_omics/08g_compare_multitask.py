"""
Step 8g - Compare: frozen encoder vs unlocking layer4 with different goals.

  frozen      : skin_ssl as it is (08e + step 5)
  diag_only   : layer4 trained only on diagnosis      (control: does fine-tuning alone help genes?)
  genes_only  : layer4 trained only on genes          (control: do genes alone break diagnosis?)
  multitask   : layer4 trained on diagnosis + genes   (the main idea)

Output: results/figures/08g_multitask_comparison.png and results/omics_multitask_summary.csv
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
GROUPS = {
    "melanocytic": ["SOX10", "MLANA", "PRAME", "MITF", "DCT"],
    "T cell": ["CD3E", "CD8A", "CD4"],
    "exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TOX"],
    "other immune": ["CD68", "CD163", "MS4A1"],
    "stroma/vessel": ["PDGFRA", "PECAM1"],
    "proliferation": ["MKI67", "TOP2A"],
}
RUNS = ["diag_only", "genes_only", "multitask"]
COL = {"frozen": "#9aa3b2", "diag_only": "#f47230", "genes_only": "#16a36b", "multitask": "#257de0"}
LABEL = {"frozen": "frozen skin_ssl", "diag_only": "unlock: diagnosis only",
         "genes_only": "unlock: genes only", "multitask": "unlock: diagnosis + genes"}

d = {t: pd.read_csv(RES / f"omics_{t}.csv") for t in RUNS if (RES / f"omics_{t}.csv").exists()}
first = next(iter(d.values()))
summ = {"frozen": first.groupby("gene").r_frozen.mean()}
for t, df in d.items():
    summ[t] = df.groupby("gene").r_multitask.mean()
summ = pd.DataFrame(summ)
grp = pd.DataFrame({k: summ.loc[v].mean() for k, v in GROUPS.items()}).T
diag = summ.loc["DIAGNOSIS bal_acc"]
out = pd.concat([grp, diag.to_frame("DIAGNOSIS bal_acc").T])
out.round(3).to_csv(RES / "omics_multitask_summary.csv")
print(out.round(3).to_string())

order = ["frozen"] + list(d)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [3.2, 1]})
x, w = np.arange(len(GROUPS)), 0.8 / len(order)
for i, t in enumerate(order):
    a1.bar(x + (i - (len(order) - 1) / 2) * w, grp[t], width=w * 0.92, color=COL[t], label=LABEL[t])
a1.set_xticks(x); a1.set_xticklabels(GROUPS)
a1.set_ylabel("mean Pearson r on the unseen Xenium block")
a1.set_title("Genes: predicted from H&E (higher = better)", loc="left")
a1.legend(frameon=False, ncol=2, loc="upper right")
a1.spines[["top", "right"]].set_visible(False)
for i, t in enumerate(order):
    a2.bar(i, diag[t], color=COL[t])
    a2.text(i, diag[t] + 0.005, f"{diag[t]:.3f}", ha="center", fontsize=10)
a2.set_ylim(0, 1)   # full axis: do not exaggerate a 0.03 difference
a2.set_xticks(range(len(order))); a2.set_xticklabels([LABEL[t].replace("unlock: ", "") for t in order],
                                                     rotation=30, ha="right", fontsize=9)
a2.set_title("Diagnosis: Kriegsmann test patients\n(balanced accuracy, 16 classes)", loc="left", fontsize=11)
a2.spines[["top", "right"]].set_visible(False)
fig.suptitle("Mini 'genes inside training': unlocking layer4 of our skin encoder (4 spatial folds, one Xenium slide)",
             fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "08g_multitask_comparison.png", dpi=140)
print("saved", FIG / "08g_multitask_comparison.png")
