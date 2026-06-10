# CombPredict GUI

Interactive graphical interface for the CombPredict multi-task drug combination synergy prediction framework.

## Overview

This GUI wraps the existing CombPredict command-line inference pipeline into a web-based application with two primary components:

1. **Flask Backend** (`backend/app.py`) exposes REST API endpoints that call the existing `run_simulation` functions from the original codebase. All four model versions (v1 through v4) are supported through a unified `/api/predict` endpoint.

2. **React Frontend** (`frontend/CombPredict_App.jsx`) provides the interactive interface with real-time backend connectivity, drug/cell-line selection, result visualization (radar charts, bar charts, viability comparisons), and simulation history tracking.

A standalone version of the frontend (`CombPredict_GUI.jsx`) is also provided; it uses built-in mock predictions for demonstration without requiring a running backend or model weights.

## Project Structure

```
CombPredict_GUI/
├── backend/
│   └── app.py                      # Flask API server
├── frontend/
│   └── CombPredict_App.jsx          # API-connected React frontend
├── requirements.txt                # Python dependencies
├── run.sh                          # Setup and launch script
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
cd CombPredict_GUI
chmod +x run.sh
./run.sh --setup
```

Or manually:

```bash
pip install flask flask-cors pyyaml
# Plus the existing CombPredict requirements (torch, rdkit, transformers, etc.)
```

### 2. Directory Layout

Place the `CombPredict_GUI/` folder inside your existing project root so that the backend can import from `Models.py`, `Preprocess_Data.py`, and related modules:

```
your_project/
├── Models.py
├── Models_old.py
├── Preprocess_Data.py
├── Preprocess_Data_Old.py
├── Summarize_viability_logs.py
├── Summarize_logs.py
├── Dataset.py
├── config.yaml
├── static/
├── utils/
├── data/
│   ├── drugs.csv
│   ├── cell_lines.csv
│   ├── sample_info.csv
│   ├── CCLE_genes_filtered.csv
│   └── ...
├── save/
│   ├── AutoEncoder/
│   ├── model/
│   └── ...
├── out/
│   ├── common_columns.csv
│   ├── drugs_desc_mean_std.csv
│   ├── drugs_morgan_mean_std.csv
│   └── ...
└── CombPredict_GUI/          <-- this folder
    ├── backend/
    ├── frontend/
    └── ...
```

### 3. Launch

```bash
cd CombPredict_GUI
./run.sh
```

The server starts on `http://localhost:5000`. The API health check endpoint is at `http://localhost:5000/api/health`.

For development with auto-reload:

```bash
./run.sh --dev
```

### 4. Using the Standalone Frontend (No Backend Needed)

The file `CombPredict_GUI.jsx` (in the outputs directory) is a self-contained React component with built-in mock predictions. It runs directly in any React environment and demonstrates the full interface without requiring model weights or a running Flask server.

## API Endpoints

| Method | Path                 | Description                                    |
|--------|----------------------|------------------------------------------------|
| GET    | `/api/health`        | Server status, device info, config             |
| GET    | `/api/drugs`         | List all drugs (supports `?q=` search)         |
| GET    | `/api/cell_lines`    | List all cell lines (supports `?q=` search)    |
| GET    | `/api/synergy_data`  | Sample synergy records (supports `?limit=`)    |
| POST   | `/api/predict`       | Run single prediction                          |
| POST   | `/api/batch_predict` | Run batch pairwise predictions                 |
| GET    | `/api/config`        | Current model configuration                    |
| PUT    | `/api/config`        | Update model configuration                     |

### Prediction Request Body

```json
{
  "drug1": "5-FU",
  "drug2": "Cisplatin",
  "cellLine": "A549",
  "modelVersion": 2,
  "conc1": 1e-6,
  "conc2": 1e-6,
  "smiles1": false,
  "smiles2": false
}
```

### Prediction Response (v2 example)

```json
{
  "synergyLoewe": 12.45,
  "drug1Sensitivity": 22.30,
  "drug2Sensitivity": 15.80,
  "bliss": 8.90,
  "hsa": 14.20,
  "zip": 5.60,
  "ic50Drug1": 3.45,
  "ic50Drug2": 7.82,
  "drug1": "5-FU",
  "drug2": "Cisplatin",
  "cellLine": "A549",
  "modelVersion": 2
}
```

### Batch Request

```json
{
  "drugs": ["5-FU", "Cisplatin", "Paclitaxel"],
  "cellLines": ["A549", "MCF7"],
  "modelVersion": 2
}
```

## Model Versions

| Version | Input Encoding          | Outputs                                      |
|---------|-------------------------|----------------------------------------------|
| v1      | Morgan + Desc AEs       | Loewe synergy, drug sensitivity (RI)         |
| v2      | ChemBERTa-77M-MLM       | Loewe, Bliss, HSA, ZIP, RI, IC50             |
| v3      | ChemBERTa + ALMANAC     | All v2 outputs with expanded dataset         |
| v4      | ChemBERTa + conc input  | Monotherapy and combination viability        |

## Notes

- The backend automatically detects CUDA availability and falls back to CPU.
- Drug names with spaces should use underscores in command-line usage but are handled automatically through the GUI.
- The frontend polls the backend health endpoint every 30 seconds and displays connection status in the header.
- Simulation history is maintained in-memory (per session) and displayed below prediction results.
