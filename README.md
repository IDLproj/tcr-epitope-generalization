# tcr-epitope-generalization

Do TCR–epitope binding predictors generalize to epitopes they have never seen?

Models in this area score well on standard benchmarks, but that is usually measured
on splits where the same epitopes appear in training and test. We rebuilt the
evaluation so that held-out epitopes are genuinely unseen, then measured
performance as a function of how far each test epitope sits from its nearest
training epitope. Three model families are compared under identical splits: a
physicochemical logistic regression, a dual-branch CNN, and classifiers built on
frozen ESM-2 embeddings.

All three land close to chance on unseen epitopes.

| Model | AUROC (epitope-disjoint, 5 seeds) |
| --- | --- |
| Dual-branch CNN | 0.548 |
| CNN + frozen ESM-2 channels | 0.543 |
| ESM-2 mean-pooled, MLP head | 0.488 |
| Logistic regression (concat) | 0.482 |
| ESM-2 mean-pooled, linear head | 0.473 |

The same CNN reaches 0.719 on a random split of the same data and drops to 0.542
once epitopes are held out (seed 0). Per-epitope AUROC falls as distance from the
training set grows (Spearman ρ = −0.183, p = 0.022), and removing test pairs whose
receptor also appears in training takes the CNN down to 0.508.

## Setup

NetTCR-2.2 (Jensen & Nielsen, eLife 2024) is included as a submodule and is used
only to validate the evaluation pipeline.

```bash
git clone --recursive https://github.com/IDLproj/tcr-epitope-generalization.git
cd tcr-epitope-generalization
pip install -r requirements.txt
```

`requirements.txt` covers the CNN and logistic regression paths. The ESM-2 models
additionally need `transformers`, and `bootstrap_ci.py` needs `scipy`.

## Data

Two datasets, with different jobs.

**NetTCR-2.2 limited** (`data/`) is a 34,352-pair set across 26 peptides with five
predefined cross-validation partitions. It is used only to check that our metric
code is correct. Scoring the authors' released predictions with our pipeline gives
a pooled AUROC of 0.878 against their published 0.892.

**TChard** (Grazioli et al. 2022, [Zenodo 6962043](https://doi.org/10.5281/zenodo.6962043))
produces every result reported in the paper. We use the randomized-negative (RN)
setting, keep the 157 epitopes with at least 100 positive rows, and build
epitope-disjoint and random splits over five seeds each.

## Reproducing

Run from the repository root. Steps 2 to 4 are independent of each other.

```bash
# 1. Build the splits (hard and random, seeds 0-4)
python src/make_tchard_splits.py --input path/to/tc-hard.zip --split-type hard
python src/make_tchard_splits.py --input path/to/tc-hard.zip --split-type random

# 2. Dual-branch CNN, and the ESM-2 channel variant
python src/run_cnn.py --config configs/cnn_tchard_full.yaml
python src/run_cnn.py --config configs/esm_tchard_full.yaml

# 3. ESM-2 pooled models
python src/esm_features.py --csv splits/train.csv splits/val.csv splits/test.csv \
    --out cache/esm2_35M.pt --model facebook/esm2_t12_35M_UR50D
python src/run_esm_mlp.py --config configs/esm_mlp_RN_hard_seed0.yaml

# 4. Logistic regression baseline
python src/run_lr.py --neg-mode RN --split-type hard --seed 0

# 5. Analysis, in this order
python src/epitope_distance.py
python src/evaluate_by_distance.py
python src/bootstrap_ci.py
python src/failure_analysis.py
python src/split_comparison.py
python src/plot_performance_vs_distance.py
python src/plot_ablations.py
```

**`--seeds` rewrites the manifest.** Passing `--seeds 0` to `make_tchard_splits.py`
regenerates that seed and rewrites `manifest.json` with only the seeds named, so the
definitions for the others are dropped. Pass every seed you want recorded, or check
the manifest afterwards.

The analysis scripts in step 5 read from the prediction and metric files on disk and
do not re-run training, so they need re-running after any new model run or the
summary tables and figures will be stale.

## Layout

```
configs/    one YAML per run (model, split, seed, ablation setting)
src/        models, training, evaluation, analysis
splits/     generated train/val/test splits and the seed manifest
results/
  predictions/     per-pair scores from the neural models
  predictions_lr/  per-pair scores from logistic regression
  metrics/         per-run metrics, distance bins, bootstrap CIs, failure cases
  figures/         learning curves and the report figures
  checkpoints/     best-epoch weights and per-run loss histories
external/   NetTCR-2.2 submodule
reports/    the write-up
```

Ablation settings are named in `src/cnn.py` as `full`, `receptor_only` and
`peptide_only`. The ablation masks a branch after pooling, so parameter counts are
unchanged across the three settings.

## Models

**Dual-branch CNN** (15,265 parameters). Each sequence gets its own branch: a learned
21×16 embedding, a width-3 convolution with 64 filters, then a masked global max-pool
that excludes padded positions. The two 64-dim summaries are concatenated and a small
MLP predicts binding. The branches never interact before pooling, so any
residue-to-residue dependency has to be recovered from two independent summaries.

**ESM-2 variants.** ESM-2 (35M, 480-dim) is frozen throughout and its embeddings are
cached once per unique sequence. The channel variant compresses per-residue embeddings
to 64 dims with a 1×1 convolution and feeds them alongside the learned embeddings into
the same encoder, so the architecture is otherwise unchanged. The pooled variants
average over residues and predict from the concatenated pair, discarding position.

**Logistic regression** over 26 physicochemical features per sequence: 20 composition
fractions, length, and five residue-averaged scales (Kyte-Doolittle hydropathy, charge,
polarity, volume, aromaticity). Balanced class weights, C = 1, L-BFGS.

## Known limits

- CDR3β only. No α chain, no other CDR regions, no MHC allele.
- Randomized negatives may contain true binders that have not been assayed.
- The random-split control was run on a single seed.
- Epitopes with fewer than 100 positive rows are excluded, so the evaluation is
  over the better-represented end of the dataset.
- Receptor-only models score below chance and we could not explain why. Receptor
  frequency in training correlates with predicted score at only r = 0.022.

## References

Jensen & Nielsen (2024), *eLife* 12:RP93934 · Grazioli et al. (2022),
*Front. Immunol.* 13:1014256 · Lin et al. (2023), *Science* 379:1123–1130 ·
Castorina et al. (2025), *PLoS ONE* 20(5):e0324011