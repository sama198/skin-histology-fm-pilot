# Skin histology foundation model pilot, with spatial omics

A small proof of concept with two questions:

1. **Images:** does an ImageNet ResNet-18 improve if it continues training on skin tiles **without labels** (SimCLR)?
2. **Omics:** can spatial transcriptomics from the same tissue section teach that model more biology from H&E?

> Research and learning project. One Xenium slide from one patient, one training seed. Not for clinical use.

## Main results

**Images.** Linear probe on frozen embeddings, 16 tissue classes, test patients never used for training (balanced accuracy):

| Labels per class | Random weights | ImageNet | ImageNet + skin SimCLR |
|---|---|---|---|
| 5 | 0.38 | 0.61 | **0.69** |
| 20 | 0.43 | 0.72 | **0.78** |
| 100 | 0.45 | 0.78 | **0.83** |
| all (up to 500) | 0.51 | 0.81 | **0.85** |

![Accuracy vs labels](results/figures/06a_accuracy_vs_labels.png)

**Omics.** 1,536 H&E patches of 100 µm, each paired with its measured genes. The last block of the encoder (`layer4`) is trained with different goals. Genes are scored as mean Pearson r on held-out slide regions (4-fold spatial cross-validation):

| Encoder | Melanocytic genes (r) | T-cell genes (r) | Diagnosis (balanced accuracy) |
|---|---|---|---|
| Frozen skin SimCLR | 0.631 | 0.566 | 0.849 |
| Trained on diagnosis only | 0.656 | 0.472 | 0.881 |
| Trained on genes only | 0.699 | 0.632 | 0.849 |
| Trained on diagnosis + genes | **0.709** | 0.629 | 0.880 |

![Multitask comparison](results/figures/08g_multitask_comparison.png)

### What the follow-up checks showed

- **The T-cell signal is the one that holds.** Inside tumour-rich patches, T-cell genes stay at r = 0.54–0.56 after training with genes (frozen 0.48, colour only 0.41).
- **The melanocytic score mostly separates tumour from normal skin.** Inside the tumour it falls to about 0.16 (about 0.22 with a fairer choice of tumour patches).
- **Genes did not improve diagnosis.** That gain came from the diagnosis labels, also when only 5, 20 or 100 labels per class were used.
- **Transfer to other patients.** A gene score learnt on the Xenium slide, without diagnosis labels, separated melanoma from naevus in the Kriegsmann test patients: AUROC 0.86 per patient (95% CI 0.73–0.97; 19 vs 18 patients). Colour alone: 0.62. Naevi express these genes too but scored low, so the score probably means "looks like this tumour" and is not a gene measurement.
- **Treatment-related genes.** A partial T cell-inflamed score (12 of 18 published genes) reached r = 0.67, or 0.57 inside the tumour. PD-1 itself was poor (0.23).

## Limitations

- The omics part is one slide from one patient, with one seed. Held-out regions are still the same tumour.
- Colour alone is a strong baseline: AUROC 0.94 for "tumour-rich patch" against 0.95 for the skin encoder.
- SimCLR embeddings group more by patient than ImageNet ones (nearest neighbour from the same patient: 0.49 → 0.65, a one-off check not included as a script). This may be a batch effect.
- Predicted RNA is not protein, so the "virtual IHC" maps have not been checked against real IHC.
- There are no treatment-response data, and the RNA counts do not show BRAF mutations.

## Data

The datasets are **not** included. Both are CC BY 4.0.

| Dataset | Used for | Put it in |
|---|---|---|
| Kriegsmann et al. 2022, skin tiles, heiDATA, [doi:10.11588/data/7QCR8S](https://doi.org/10.11588/data/7QCR8S) | Steps 1–6, 8f–8j | `data/extracted/` (so that `data/extracted/data/tiles-v2.csv` exists) |
| 10x Genomics, Xenium Prime 5K, FFPE human primary dermal melanoma, from the [10x datasets page](https://www.10xgenomics.com/datasets) | Step 8 | see below |

```
08_omics/data/raw/     he_image.ome.tif, he_imagealignment.csv
08_omics/data/xenium/  cells.parquet, cell_feature_matrix.h5, transcripts.parquet, cell_boundaries.parquet
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run the scripts in order. They use the GPU of an Apple Silicon Mac if there is one, otherwise the CPU.

| Step | Script | What it does |
|---|---|---|
| 0 | `00_check_env.py` | Checks the environment |
| 1 | `01_explore_data.py` | Counts tiles and patients, checks for patient leakage (129,364 tiles, 386 patients, 0 leakage) |
| 2 | `02_make_subsets.py` | 20,000 unlabelled tiles, 7,636 probe-train and 4,566 probe-test tiles |
| 3 | `03_pretrain_simclr.py` | SimCLR pretraining, 10 epochs (loss 1.88 → 1.32) |
| 4 | `04_extract_embeddings.py` | Embeddings from the random, ImageNet and skin encoders |
| 5 | `05_linear_probe.py` | Linear probe with 5, 20, 100 and all labels per class |
| 6 | `06_figures.py` | Figures 06a–06d |

Then, from `08_omics/`:

| Step | Script | What it does |
|---|---|---|
| 8b | `08b_first_look.py` | H&E, cells and RNA on the same section |
| 8c | `08c_make_patches.py` | Cuts 100 µm patches and sums their gene counts (`08c_visual.py` makes an interactive page) |
| 8d | `08d_embed_patches.py` | Patch embeddings, plus a colour-only control |
| 8e | `08e_gene_heads.py` | Ridge regression from embedding to genes, spatial cross-validation |
| 8f | `08f_multitask.py` | Trains `layer4` on diagnosis and/or genes |
| 8g | `08g_compare_multitask.py` | Compares the versions |
| 8h | `08h_why_no_diagnosis_gain.py` | Few labels, melanoma vs naevus, transfer to other patients |
| 8i | `08i_treatment_genes.py` | Treatment-related genes and signatures |
| 8j | `08j_check_transfer.py` | Controls for the transfer result |
| 8k, 8l | `08k_inside_tumour.py`, `08l_train_inside_tumour.py` | Does the gene signal hold inside the tumour? |

Step 8f needs three runs before 8g:

```bash
python 08f_multitask.py
python 08f_multitask.py --w_gene 0 --tag diag_only
python 08f_multitask.py --w_diag 0 --tag genes_only
```

There is no Step 7 script. Result tables are in `results/` and figures in `results/figures/`.

## Credits

Figures that show tissue are derived from the two CC BY 4.0 datasets above: Kriegsmann et al. 2022 (figures 01b, 03a) and 10x Genomics (figures 08b, 08e).
