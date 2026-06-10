# CombPredict

Model-guided Design of Experiment (DoE) for drug combination screening. CombPredict uses the
DeepViability surrogate to predict a full dose-response viability surface, score candidate wells on
five criteria (synergy, surface gradient, epistemic uncertainty, cell-kill, information weighting),
select concentrations with seven dose-selection algorithms (three space-filling, three saliency-based,
and a reconstruction-optimal integrated-variance Gaussian-process selector), allocate replicates, and
emit plate layouts for standard liquid-handling robots. It ships as a Flask web app with a
single-page frontend.

## Install

```bash
python -m venv .venv
. .venv/Scripts/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.11 recommended. Inference runs on CPU; no GPU required. The first run downloads the
`DeepChem/ChemBERTa-77M-MLM` tokenizer/encoder from Hugging Face.

## Model weights and feature data (from Zenodo)

The trained surrogate ensemble and the cell-line feature data are too large for this repository and
are archived on Zenodo (see the DOI in `CITATION.cff`). After downloading:

- extract the model ensemble (3 folds) into `save/model/` so that `save/model/fold_0.pth` exists;
- place the cell-line feature files into `data/` (e.g. `CCLE_expression_full.csv`,
  `cell_line_features.csv`).

`config.yaml` already points at `save/model/` and carries the surrogate's normalization constants.

## Run the web app

```bash
start_server.bat                                    # Windows
python MTLSynergy_GUI/backend/app.py --port 8080    # any OS
```

Open <http://localhost:8080>. Three interfaces: Simulation (predicted viability heatmaps),
Experimental Comparison (overlay measured data), and Design of Experiment (plate layouts and a
ranked comparison across the seven selectors and six objectives). The page loads instantly; the
first model-backed request lazily loads the ensemble on CPU (~20-40 s), and later requests are fast.

## Reproduce the external validation

With the server running and the weights/feature data in place:

```bash
python validate_flobak.py     # external Flobak validation (per-combination PCC table)
```

## Data

- `data/fadu_pyronaridine_oxaliplatin_replicates.csv` - four-replicate FaDu validation data (CC-BY 4.0).
- `data/DATA_DICTIONARY.md` - column definitions.
- `MODEL_CARD.md` - surrogate inputs/outputs, ensemble, training data, known failure modes.

## Citation

See `CITATION.cff`. Code is MIT-licensed; the four-replicate FaDu data are CC-BY 4.0 (`LICENSE`).
