# Data Dictionary

## `fadu_pyronaridine_oxaliplatin_replicates.csv`
Four biological replicates of the pyronaridine + oxaliplatin dose-response matrix on the FaDu
head-and-neck squamous carcinoma cell line. Tidy (long) format, 384 rows (4 replicates x 8 x 12).

| Column | Type | Units | Description |
|---|---|---|---|
| `replicate` | int | 1-4 | Biological replicate index |
| `pyronaridine_uM` | float | micromolar | Pyronaridine (Drug 1) concentration; 0 = monotherapy/control row |
| `oxaliplatin_uM` | float | micromolar | Oxaliplatin (Drug 2) concentration; 0 = monotherapy/control column |
| `viability_percent` | float | percent | Viability relative to untreated control (100 = full viability, 0 = complete kill) |

Grid: pyronaridine in {0, 0.2, 0.6, 1.7, 5, 15, 45, 135} uM; oxaliplatin in
{0, 0.07, 0.12, 0.19, 0.30, 0.48, 0.76, 1.22, 1.95, 3.13, 5.00, 8.00} uM. The (0,0) cell is the
blank. The 7x11 interior (both concentrations > 0) is the combination block used throughout the paper.
Synergy metrics divide these percentages by 100 to obtain fractional viability.

## `oneil_summary_idx.csv`  (DeepViability combination training manifest + CV split)
One row per training (drug A, drug B, cell line) combination from the O'Neil screen.

| Column | Description |
|---|---|
| `drug_row_idx`, `drug_col_idx` | Drug indices into `drugs.csv` (`id` column) |
| `cell_line_idx` | Cell-line index into `cell_lines.csv` (`id` column) |
| `synergy_loewe` | Loewe synergy score |
| `syn_fold` | Cross-validation fold assignment (0-4) used to train/hold-out the ensemble |
| `sen_fold_1`, `sen_fold_2`, `fold` | Additional fold/sensitivity bookkeeping columns |

Used to assert no train/test leakage: the external Flobak set (PI-103-anchored pairs) is the
complement of this training set (PI-103 absent from training).

## External data
- `Data/Secondary screen/NTNU_HTS_secondary_viability_Biological_Average.tsv` — Flobak et al.
  (2019) secondary screen (viability fraction, with monotherapy and combination rows).
- `external/` — cache for DrugComb FORCINA/CLOUD downloads via `fetch_external_data.py`
  (see `external/MANIFEST.json` for checksums, sources, and access date).
