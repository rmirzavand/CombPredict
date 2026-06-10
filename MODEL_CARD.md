# Model Card — DeepViability (CombPredict surrogate, "ViabNet" v4 ensemble)

## Overview
DeepViability is a multi-task deep neural network that predicts drug-combination and monotherapy
cell viability from chemical and genomic inputs. CombPredict uses it as the surrogate that drives
dose selection, plate-layout design, and replicate allocation. The model architecture and training
are described in the companion paper (Golestaneh Talaei et al., "DeepViability", submitted).

## Inputs
A 1,026-dimensional vector assembled from:
- **ChemBERTa embeddings** of two drugs, 384 dimensions each (768 total), from
  DeepChem/ChemBERTa-77M-MLM applied to canonical SMILES.
- **Log-normalized concentrations**, one scalar per drug (2 total).
- **Cell-line code**, 256 dimensions, from an autoencoder trained on CCLE RNA-seq profiles.

## Outputs
- Monotherapy viability and combination viability, on a fractional [0, 1] scale.
- Synergy scores (Bliss, HSA) are computed downstream from the predicted surface, not output directly.

## Ensemble
- **K = 3** independently trained folds (`save/model/fold_{0,1,2}.pth`, each with its
  `_chemberta` and `_cellLineAE` companions). The ensemble mean is the prediction; the ensemble
  standard deviation is the epistemic uncertainty used by the dose-selection algorithms.
- IMPORTANT: the runtime ensemble loader requires every fold's `_chemberta`/`_cellLineAE`
  companion files to be present in the model directory; with companions for only one fold the
  ensemble silently collapses to K=1 and the uncertainty term becomes identically zero. `config.yaml`
  must point at a directory holding the complete K=3 set (`save/model/`).

## Training data
- **Combination training corpus: O'Neil drug-combination screen** (38 drugs x 39 cell lines,
  22,737 combinations; `data/oneil_summary_idx.csv`), with a 5-fold cross-validation split
  (`syn_fold`). (Note: the manuscript text refers to NCI-ALMANAC; the training manifest in this
  repository is O'Neil. See SIMULATION_REPORT.md.)
- Monotherapy / concentration-response signal from `dose-response.csv`.

## Performance (validation pair, pyronaridine + oxaliplatin on FaDu)
- Combination viability: PCC 0.871, Spearman 0.736, RMSE 10.31% vs the four-replicate mean.
- Monotherapy: pyronaridine PCC 0.943, oxaliplatin PCC 0.956.
- External (Flobak 2019, 36 PI-103-anchored combinations disjoint from training): median PCC 0.77.

## Known failure modes and limitations
- **Atypical transcriptomes.** Accuracy drops on cell lines with distinct gene-expression profiles,
  e.g. SF-295 (glioblastoma), mean PCC ~0.47. Apply model-guided designs on such lines with care.
- **Underrepresented chemotypes.** Specialized inhibitors poorly represented in training (e.g. the
  RSK inhibitor BI-D1870) predict less accurately.
- **Epistemic vs aleatoric uncertainty.** Ensemble uncertainty reflects training-data gaps, not
  experimental noise (PCC 0.15 with replicate standard deviation); it is suitable for active learning
  and surrogate refinement, not for predicting where replicates reduce measurement noise.
- **Synergy magnitude.** The model captures the spatial pattern of interaction better than the
  absolute synergy magnitude; on near-antagonistic surfaces Bliss correlation is dominated by noise.
- **Drug-order sensitivity.** Row/column drugs use separate normalization; CombPredict averages
  forward and reverse orderings for approximate order invariance.

## Intended use
Pre-experiment design guidance (concentration selection, plate layout) for two-drug combination
viability screens within the chemical and genomic space covered by training. Not a substitute for
experimental measurement; not validated for clinical decision-making.
