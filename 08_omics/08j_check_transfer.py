"""
Step 8j - Is the surprising transfer result of 08h real?
Gene score learnt on Xenium (no diagnosis labels) -> melanoma vs naevus / melanoma vs rest on Kriegsmann.
Controls: every fold separately, colour-only features, frozen encoder, one value per patient.
"""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; RES = HERE.parent / "results"
MEL5 = ["SOX10", "MLANA", "PRAME", "MITF", "DCT"]

def colour_features(img):                       # same as 08d
    im = img.resize((224, 224))
    a = np.asarray(im).reshape(-1, 3) / 255.0; h = np.asarray(im.convert("HSV")).reshape(-1, 3) / 255.0
    return np.concatenate([a.mean(0), a.std(0), h.mean(0), h.std(0),
                           np.histogram(h[:, 0], bins=6, range=(0, 1))[0] / len(h),
                           np.histogram(h[:, 2], bins=6, range=(0, 1))[0] / len(h)])

te = pd.read_csv(RES / "splits/probe_test.csv"); xen = pd.read_csv(HERE / "data/patches.csv")
Y = np.log1p(xen[MEL5].values / xen.total_counts.values[:, None] * 1e4)
c = te.class_int.values; mel, nae = c == 12, c == 1; pair = mel | nae
feats = {"colour only": (np.load(HERE / "data/embeddings/colour.npy"),
                         np.stack([colour_features(Image.open(p).convert("RGB")) for p in te.path]))}
for n, t in [("frozen", "skin_simclr")] + [(f"genes_only fold {f}", f"genes_only_fold{f}") for f in range(4)]:
    d = np.load(HERE / f"data/embeddings_ft/resnet18_{t}.npz"); feats[n] = (d["xen"], d["te"])
print(f"test tiles: melanoma {mel.sum()} from {te.case[mel].nunique()} patients, naevus {nae.sum()} from {te.case[nae].nunique()} patients")
rows, S = [], {}
for n, (a, b) in feats.items():
    S[n] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13), alpha_per_target=True)).fit(a, Y).predict(b).mean(1)
S["genes_only mean of 4"] = np.mean([S[f"genes_only fold {f}"] for f in range(4)], 0)
rng = np.random.default_rng(0)
for n, s in S.items():
    g = pd.DataFrame(dict(case=te.case[pair], mel=mel[pair], s=s[pair])).groupby(["case", "mel"]).s.mean().reset_index()
    pm, pn = g.s[g.mel].values, g.s[~g.mel].values
    auc = lambda x, z: roc_auc_score(np.r_[np.ones(len(x)), np.zeros(len(z))], np.r_[x, z])
    bs = [auc(rng.choice(pm, len(pm)), rng.choice(pn, len(pn))) for _ in range(2000)]
    rows.append(dict(features=n, mel_vs_naevus=roc_auc_score(mel[pair], s[pair]), mel_vs_all=roc_auc_score(mel, s),
                     per_patient=auc(pm, pn), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows).round(3); r.to_csv(RES / "omics_why_transfer_checks.csv", index=False); print(r.to_string(index=False))
