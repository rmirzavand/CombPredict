"""
CombPredict Backend API
Flask server that wraps the CombPredict inference pipeline
and exposes REST endpoints for the GUI frontend.
"""

import os
import sys
import json
import yaml
import traceback
import numpy as np
import pandas as pd
import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Add parent directory so existing modules can be imported directly
# ---------------------------------------------------------------------------
# app.py is at CombPredict-main/CombPredict_GUI/backend/app.py
# We need PROJECT_ROOT = CombPredict-main/ (three levels up)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))          # .../backend/
_GUI_DIR  = os.path.dirname(_THIS_DIR)                          # .../CombPredict_GUI/
PROJECT_ROOT = os.path.dirname(_GUI_DIR)                        # .../CombPredict-main/
sys.path.insert(0, PROJECT_ROOT)
print(f"PROJECT_ROOT resolved to: {PROJECT_ROOT}")

# ---------------------------------------------------------------------------
# Stub out optional modules only needed for offline preprocessing
# ---------------------------------------------------------------------------
import types

_OPTIONAL_STUBS = ["cmapPy", "cmapPy.pandasGEXpress", "cmapPy.pandasGEXpress.parse"]
for _mod_name in _OPTIONAL_STUBS:
    if _mod_name not in sys.modules:
        sys.modules[_mod_name] = types.ModuleType(_mod_name)
        if _mod_name.endswith(".parse"):
            sys.modules[_mod_name].parse = None

# Use non-interactive matplotlib backend (avoids Tk errors on headless servers)
import matplotlib
matplotlib.use("Agg")

from Models_old import MTLSynergy as CombPredictV1, MTLSynergy2 as CombPredictV1_2, ChemBERTaEncoder, CellLineAE, DrugAE
import Models
from Preprocess_Data_Old import prepareCellLine, prepareDrug
from Preprocess_Data import get_smiles, get_smiles_almanac, ALMANAC_NAMES
from Summarize_viability_logs import MEAN_STDS, CONC_MEAN_STDS, remove_module_prefix
from static.constant import (
    MTLSynergy_InputDim, Ver3_MTLSynergy_InputDim,
    Ver3_CellAE_OutputDim, CellAE_OutputDim, DrugAE_OutputDim
)

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend"),
    static_url_path="/static"
)
CORS(app)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS = [[4096, 2048, 1024, 1024], [2048, 1024, 512, 512]]
IC50_ROW_MEAN = 18.328315699034636
IC50_ROW_STD  = 137.18380291202186

# ---------------------------------------------------------------------------
# Configuration loader
# ---------------------------------------------------------------------------
def load_config():
    config_path = os.path.join(PROJECT_ROOT, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "model_version":     4,
        "model_path":        "save/model/fold_2.pth",
        "drugAE_path":       "save/AutoEncoder/DrugAE_",
        "cellAE_path":       "save/AutoEncoder/CellLineAE_",
        "chemberta_v4_path": "save/model/fold_2_chemberta.pth",
        "cellAE_v4_path":    "save/model/fold_2_cellLineAE.pth",
    }

CONFIG = load_config()

def _conc_stats(key):
    """Concentration log-normalization (mean, std) for axis key 'row'/'col'.
    Defaults to the constants in CONC_MEAN_STDS but can be overridden per
    checkpoint via config.yaml (conc_row_mean/std, conc_col_mean/std) so a
    checkpoint trained with a different concentration normalization
    is fed correctly-scaled doses."""
    from Summarize_viability_logs import CONC_MEAN_STDS as _C
    m, s = _C[key]
    return (float(CONFIG.get(f"conc_{key}_mean", m)),
            float(CONFIG.get(f"conc_{key}_std",  s)))

# ---------------------------------------------------------------------------
# Drug and Cell Line database helpers
# ---------------------------------------------------------------------------

def load_drugs_db():
    for p in [
        os.path.join(PROJECT_ROOT, "data", "drugs.csv"),
        os.path.join(PROJECT_ROOT, "drugs.csv"),
    ]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            results = [
                {
                    "id":        int(r.get("id", 0)),
                    "name":      str(r.get("name", "")),
                    "from_oneil": str(r.get("from_oneil", "No")) == "Yes",
                }
                for r in df.to_dict(orient="records")
            ]
            print(f"Loaded {len(results)} drugs from {p}")
            return results
    print("WARNING: drugs.csv not found")
    return []

def load_cell_lines_db():
    import re as _re
    names_set = set()
    results   = []

    for p in [
        os.path.join(PROJECT_ROOT, "data", "cell_lines.csv"),
        os.path.join(PROJECT_ROOT, "cell_lines.csv"),
    ]:
        if os.path.exists(p):
            df = pd.read_csv(p)
            for _, row in df.iterrows():
                name = str(row.get("name", "")).strip()
                if name and name not in names_set:
                    names_set.add(name)
                    results.append({
                        "name":      name,
                        "from_oneil": str(row.get("from_oneil", "No")) == "Yes",
                        "source":    "curated",
                    })
            print(f"Loaded {len(results)} cell lines from {p}")
            break

    ccle_path = os.path.join(PROJECT_ROOT, "data", "CCLE_genes_filtered.csv")
    si_path   = os.path.join(PROJECT_ROOT, "data", "sample_info.csv")

    if os.path.exists(ccle_path) and os.path.exists(si_path):
        try:
            ccle_ids    = set(pd.read_csv(ccle_path, usecols=[0]).iloc[:, 0].values)
            si_df       = pd.read_csv(si_path)
            si_in_ccle  = si_df[si_df["DepMap_ID"].isin(ccle_ids)]
            extra = 0
            for _, row in si_in_ccle.iterrows():
                raw_name = str(row.get("stripped_cell_line_name", "")).strip()
                if raw_name and raw_name not in names_set:
                    clean   = _re.sub(r"[-. ]", "", raw_name).upper()
                    already = any(_re.sub(r"[-. ]", "", n).upper() == clean for n in names_set)
                    if not already:
                        names_set.add(raw_name)
                        results.append({"name": raw_name, "from_oneil": False, "source": "CCLE"})
                        extra += 1
            if extra:
                print(f"Added {extra} extra cell lines from sample_info.csv (with CCLE data)")
        except Exception as e:
            print(f"Warning: could not merge sample_info.csv: {e}")

    print(f"Total cell lines available: {len(results)}")
    return results

_DRUGS_CACHE      = None
_CELL_LINES_CACHE = None

def get_drugs():
    global _DRUGS_CACHE
    if _DRUGS_CACHE is None:
        _DRUGS_CACHE = load_drugs_db()
    return _DRUGS_CACHE

def get_cell_lines():
    global _CELL_LINES_CACHE
    if _CELL_LINES_CACHE is None:
        _CELL_LINES_CACHE = load_cell_lines_db()
    return _CELL_LINES_CACHE

# ---------------------------------------------------------------------------
# Model caches for v1 / v2 / v3 -- load once, reuse on every request
# ---------------------------------------------------------------------------
_V1_CACHE = {}
_V2_CACHE = {}
_V3_CACHE = {}

def _load_v1_models():
    if _V1_CACHE.get("loaded"):
        return _V1_CACHE

    ae_out   = DrugAE_OutputDim    # 128
    cl_out   = CellAE_OutputDim    # 256
    drugAE_p = os.path.join(PROJECT_ROOT, CONFIG["drugAE_path"] + str(ae_out) + ".pth")
    cellAE_p = os.path.join(PROJECT_ROOT, CONFIG["cellAE_path"] + str(cl_out) + ".pth")
    model_p  = os.path.join(PROJECT_ROOT, CONFIG.get("model_v1_path", "save/fold_0.pth"))

    for label, path in [("DrugAE", drugAE_p), ("CellLineAE", cellAE_p), ("v1 model", model_p)]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} weights not found: {path}")

    drugAE = DrugAE(output_dim=ae_out).to(device)
    cellAE = CellLineAE(output_dim=cl_out).to(device)
    # v1 checkpoint: drug_cell_line_layer.0.weight = [4096, 384] confirmed from error
    # hidden dims = [4096, 2048, 2048, 1024], input = DrugAE(128) + CellAE(256) = 384
    mtl    = CombPredictV1([4096, 2048, 2048, 1024], ae_out + cl_out).to(device)

    drugAE.load_state_dict(remove_module_prefix(torch.load(drugAE_p, map_location=device))); drugAE.eval()
    cellAE.load_state_dict(remove_module_prefix(torch.load(cellAE_p, map_location=device))); cellAE.eval()
    mtl.load_state_dict(remove_module_prefix(torch.load(model_p,    map_location=device))); mtl.eval()

    _V1_CACHE.update(drugAE=drugAE, cellAE=cellAE, mtl=mtl, loaded=True)
    print("v1 models loaded and cached")
    return _V1_CACHE


def _load_v2_models():
    if _V2_CACHE.get("loaded"):
        return _V2_CACHE

    from transformers import RobertaTokenizer, logging as hf_logging
    hf_logging.set_verbosity_error()

    cl_out   = CellAE_OutputDim           # 256
    # v2 checkpoint: drug_cell_line_layer input = chemBERTa(384) + CellAE(256) = 640
    # MTLSynergy architecture: Linear(input_dim → hidden[0]) where input is ONE drug + cell
    inp_dim  = 384 + cl_out               # 640  (NOT MTLSynergy_InputDim which is 1024)
    cellAE_p = os.path.join(PROJECT_ROOT, CONFIG["cellAE_path"] + str(cl_out) + ".pth")
    model_p  = os.path.join(PROJECT_ROOT, CONFIG.get("model_v2_path", "save/chp2/fold_0.pth"))

    tokenizer = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    chemBERTa = ChemBERTaEncoder().to(device)
    cellAE    = CellLineAE(output_dim=cl_out).to(device)
    # Use CombPredictV1 (MTLSynergy) with the correct input_dim=640
    # Try loading with DataParallel prefix first, fall back to plain
    mtl = CombPredictV1([8192, 4096, 4096, 2048], inp_dim).to(device)

    cellAE.load_state_dict(torch.load(cellAE_p, map_location=device)); cellAE.eval()
    sd = torch.load(model_p, map_location=device)
    # Handle checkpoints saved with DataParallel (module. prefix)
    sd = remove_module_prefix(sd)
    mtl.load_state_dict(sd); mtl.eval()

    _V2_CACHE.update(tokenizer=tokenizer, chemBERTa=chemBERTa,
                     cellAE=cellAE, mtl=mtl, loaded=True)
    print("v2 models loaded and cached")
    return _V2_CACHE


def _load_v3_models():
    if _V3_CACHE.get("loaded"):
        return _V3_CACHE

    from transformers import RobertaTokenizer, logging as hf_logging
    from torch.nn import Module, Sequential, Linear, ReLU, BatchNorm1d, Dropout, Softmax
    hf_logging.set_verbosity_error()

    class _CombPredictV3(Module):
        def __init__(self, hidden_neurons, input_dim):
            super().__init__()
            self.drug_cell_line_layer = Sequential(
                Linear(input_dim, hidden_neurons[0]), BatchNorm1d(hidden_neurons[0]), ReLU(True),
                Linear(hidden_neurons[0], hidden_neurons[1]), ReLU(True))
            self.synergy_layer = Sequential(
                Linear(2 * hidden_neurons[1], hidden_neurons[2]), ReLU(True), Dropout(0.5),
                Linear(hidden_neurons[2], 128), ReLU(True))
            self.sensitivity_layer = Sequential(
                Linear(hidden_neurons[1], hidden_neurons[3]), ReLU(True), Dropout(0.5),
                Linear(hidden_neurons[3], 64), ReLU(True))
            self.synergy_out_1     = Linear(128, 1)
            self.synergy_out_2     = Sequential(Linear(128, 2), Softmax(dim=1))
            self.bliss_out         = Linear(128, 1)
            self.zip_out           = Linear(128, 1)
            self.hsa_out           = Linear(128, 1)
            self.sensitivity_out_1 = Linear(64, 1)
            self.sensitivity_out_2 = Sequential(Linear(64, 2), Softmax(dim=1))
            self.ic50              = Linear(64, 1)

        def forward(self, d1, d2, c_exp):
            d1_c = self.drug_cell_line_layer(torch.cat((d1, c_exp), 1))
            d2_c = self.drug_cell_line_layer(torch.cat((d2, c_exp), 1))
            syn  = self.synergy_layer(torch.cat((d1_c, d2_c), 1))
            d1_s = self.sensitivity_layer(d1_c)
            return (self.synergy_out_1(syn).squeeze(-1),
                    self.sensitivity_out_1(d1_s).squeeze(-1),
                    self.synergy_out_2(syn),
                    self.sensitivity_out_2(d1_s),
                    self.bliss_out(syn).squeeze(-1),
                    self.zip_out(syn).squeeze(-1),
                    self.hsa_out(syn).squeeze(-1),
                    self.ic50(d1_s).squeeze(-1))

    cl_out   = Ver3_CellAE_OutputDim
    inp_dim  = 384 + cl_out
    cellAE_p = os.path.join(PROJECT_ROOT, CONFIG["cellAE_path"] + str(cl_out) + ".pth")
    model_p  = os.path.join(PROJECT_ROOT, CONFIG.get("model_v3_path", "save/chp3/fold_0.pth"))

    tokenizer = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    chemBERTa = ChemBERTaEncoder().to(device)
    cellAE    = CellLineAE(output_dim=cl_out).to(device)
    mtl       = _CombPredictV3([8192, 4096, 4096, 2048], inp_dim).to(device)

    cellAE.load_state_dict(torch.load(cellAE_p, map_location=device)); cellAE.eval()
    mtl.load_state_dict(torch.load(model_p, map_location=device));     mtl.eval()

    _V3_CACHE.update(tokenizer=tokenizer, chemBERTa=chemBERTa,
                     cellAE=cellAE, mtl=mtl, loaded=True)
    print("v3 models loaded and cached")
    return _V3_CACHE


# ---------------------------------------------------------------------------
# Model Version 1
# ---------------------------------------------------------------------------

def run_v1(drug1, cell_line, drug2=None, smiles1=False, smiles2=False):
    cache  = _load_v1_models()
    drugAE = cache["drugAE"]
    cellAE = cache["cellAE"]
    mtl    = cache["mtl"]

    drug1_smiles = drug1 if smiles1 else get_smiles(drug1, {})
    drug2_smiles = (drug2 if smiles2 else get_smiles(drug2, {})) if drug2 else None
    if drug1_smiles is None:
        raise ValueError(f"SMILES not found for drug1: {drug1}")

    d1_t = torch.tensor(prepareDrug(drug1_smiles), dtype=torch.float32, device=device)
    d2_t = torch.tensor(prepareDrug(drug2_smiles if drug2_smiles else drug1_smiles),
                        dtype=torch.float32, device=device)
    cl_t = torch.tensor(prepareCellLine(cell_line), dtype=torch.float32, device=device)

    with torch.no_grad():
        d1_enc = drugAE.encoder(d1_t)
        d2_enc = drugAE.encoder(d2_t)
        cl_enc = cellAE.encoder(cl_t)
        syn, d1_sen, _, _ = mtl(d1_enc.unsqueeze(0), d2_enc.unsqueeze(0), cl_enc.unsqueeze(0))

    result = {
        "synergyLoewe":    float(syn.squeeze().item()),
        "drug1Sensitivity": float(d1_sen.squeeze().item()),
    }
    if drug2:
        with torch.no_grad():
            syn2, d2_sen, _, _ = mtl(d2_enc.unsqueeze(0), d1_enc.unsqueeze(0), cl_enc.unsqueeze(0))
        result["synergyLoewe"]     = float(((syn + syn2) / 2).squeeze().item())
        result["drug2Sensitivity"] = float(d2_sen.squeeze().item())
    return result


# ---------------------------------------------------------------------------
# Model Version 2
# ---------------------------------------------------------------------------

def run_v2(drug1, cell_line, drug2=None, smiles1=False, smiles2=False):
    cache     = _load_v2_models()
    tokenizer = cache["tokenizer"]
    chemBERTa = cache["chemBERTa"]
    cellAE    = cache["cellAE"]
    mtl       = cache["mtl"]

    drug1_smiles = drug1 if smiles1 else get_smiles(drug1, {})
    drug2_smiles = (drug2 if smiles2 else get_smiles(drug2, {})) if drug2 else None
    if drug1_smiles is None:
        raise ValueError(f"SMILES not found for drug1: {drug1}")

    cl_t = torch.tensor(prepareCellLine(cell_line), dtype=torch.float32, device=device)

    def _run(d1_smi, d2_smi):
        with torch.no_grad():
            d1_tok = tokenizer.encode(d1_smi, return_tensors="pt",
                                       padding="max_length", truncation=True).to(device)
            d2_tok = (tokenizer.encode(d2_smi, return_tensors="pt",
                                        padding="max_length", truncation=True).to(device)
                      if d2_smi else torch.zeros_like(d1_tok))
            return mtl(chemBERTa(d1_tok).to(device),
                       chemBERTa(d2_tok).to(device),
                       cellAE.encoder(cl_t).unsqueeze(0).to(device))

    syn, d1_sen, _, _ = _run(drug1_smiles, drug2_smiles)
    result = {
        "synergyLoewe":    float(syn.squeeze().item()),
        "drug1Sensitivity": float(d1_sen.squeeze().item()),
    }
    if drug2:
        syn2, d2_sen, _, _ = _run(drug2_smiles, drug1_smiles)
        result["synergyLoewe"]     = float(((syn + syn2) / 2).squeeze().item())
        result["drug2Sensitivity"] = float(d2_sen.squeeze().item())
    return result


# ---------------------------------------------------------------------------
# Model Version 3
# ---------------------------------------------------------------------------

def run_v3(drug1, cell_line, drug2=None, smiles1=False, smiles2=False):
    cache     = _load_v3_models()
    tokenizer = cache["tokenizer"]
    chemBERTa = cache["chemBERTa"]
    cellAE    = cache["cellAE"]
    mtl       = cache["mtl"]

    drug1_smiles = drug1 if smiles1 else get_smiles(drug1, {})
    drug2_smiles = (drug2 if smiles2 else get_smiles(drug2, {})) if drug2 else None
    if drug1_smiles is None:
        raise ValueError(f"SMILES not found for drug1: {drug1}")

    cl_t = torch.tensor(prepareCellLine(cell_line), dtype=torch.float32, device=device)

    def _run(d1_smi, d2_smi):
        with torch.no_grad():
            d1_tok = tokenizer.encode(d1_smi, return_tensors="pt",
                                       padding="max_length", truncation=True).to(device)
            d2_tok = (tokenizer.encode(d2_smi, return_tensors="pt",
                                        padding="max_length", truncation=True).to(device)
                      if d2_smi else torch.zeros_like(d1_tok))
            return mtl(chemBERTa(d1_tok), chemBERTa(d2_tok), cellAE.encoder(cl_t).unsqueeze(0))

    syn, d1_sen, _, _, bliss, zip_s, hsa, ic50 = _run(drug1_smiles, drug2_smiles)
    result = {
        "synergyLoewe":    float(syn.squeeze().item()),
        "drug1Sensitivity": float(d1_sen.squeeze().item()),
        "bliss":           float(bliss.squeeze().item()),
        "zip":             float(zip_s.squeeze().item()),
        "hsa":             float(hsa.squeeze().item()),
        "ic50Drug1":       float(ic50.squeeze().item()),
    }
    if drug2:
        syn2, d2_sen, _, _, _, _, _, ic50_2 = _run(drug2_smiles, drug1_smiles)
        result["synergyLoewe"]     = float(((syn + syn2) / 2).squeeze().item())
        result["drug2Sensitivity"] = float(d2_sen.squeeze().item())
        result["ic50Drug2"]        = float(ic50_2.squeeze().item())
    return result


# ---------------------------------------------------------------------------
# Model Version 4 -- single point (used by /api/predict)
# ---------------------------------------------------------------------------

def run_v4(drug1, conc1, cell_line, drug2=None, conc2=None,
           smiles1=False, smiles2=False):
    from transformers import RobertaTokenizer, AutoModel, logging as hf_logging
    hf_logging.set_verbosity_error()

    model_p    = CONFIG.get("model_path")
    chemberta_p = CONFIG.get("chemberta_v4_path")
    cellAE_p   = CONFIG.get("cellAE_v4_path")

    chemBERTa = AutoModel.from_pretrained(
        "DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
    tokenizer  = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
    mtl        = Models.MTLSynergy3(WEIGHTS[0], input_dim=MTLSynergy_InputDim + 2).to(device)

    for p, m in [(cellAE_p, cellLineAE), (chemberta_p, chemBERTa), (model_p, mtl)]:
        sd = torch.load(p, map_location=device)
        m.load_state_dict(remove_module_prefix(sd)); m.eval()

    mapping = pd.read_csv(ALMANAC_NAMES, delimiter="\t", dtype={"NSC": str, "Name": str})
    mapping["NSC"] = mapping["NSC"].str.strip()
    mapping = mapping.groupby("NSC")["Name"].apply(list).to_dict()

    def _resolve(name, is_smiles):
        if is_smiles:
            return name
        r = get_smiles_almanac(name, {}, mapping)
        return r[1] if r and isinstance(r, tuple) else r

    d1_smi = _resolve(drug1, smiles1)
    d2_smi = _resolve(drug2, smiles2) if drug2 else None
    if d1_smi is None:
        raise ValueError(f"SMILES not found for drug1: {drug1}")

    cl_t = torch.tensor(prepareCellLine(cell_line), dtype=torch.float32, device=device)

    def _norm_c(c, key):
        return (np.log10(max(c, 1e-15)) - CONC_MEAN_STDS[key][0]) / CONC_MEAN_STDS[key][1]

    c1_n = _norm_c(conc1, "row")
    c2_n = _norm_c(conc2, "col") if conc2 is not None else None
    unnorm = lambda x: x * MEAN_STDS[0][1] + MEAN_STDS[0][0]

    def _sim(d1s, c1, d2s, c2):
        with torch.no_grad():
            d1_tok = tokenizer(d1s, return_tensors="pt",
                               padding="max_length", truncation=True).to(device)
            d2_tok = tokenizer(d2s, return_tensors="pt",
                               padding="max_length", truncation=True).to(device) if d2s else d1_tok
            d1_enc = chemBERTa(input_ids=d1_tok["input_ids"],
                               attention_mask=d1_tok["attention_mask"],
                               token_type_ids=torch.zeros_like(d1_tok["input_ids"])
                               ).last_hidden_state[:, 0, :]
            d2_enc = chemBERTa(input_ids=d2_tok["input_ids"],
                               attention_mask=d2_tok["attention_mask"],
                               token_type_ids=torch.zeros_like(d2_tok["input_ids"])
                               ).last_hidden_state[:, 0, :]
            c1_t   = torch.tensor([[c1]], dtype=torch.float32, device=device)
            c2_t   = torch.tensor([[c2 if c2 is not None else c1]],
                                  dtype=torch.float32, device=device)
            cl_enc = cellLineAE.encoder(cl_t)
            mono, combo = mtl(d1_enc, c1_t, d2_enc, c2_t, cl_enc.unsqueeze(0))
        return unnorm(mono), unnorm(combo)

    mono1, combo1 = _sim(d1_smi, c1_n, d2_smi, c2_n)

    if drug2:
        mono2, combo2 = _sim(d2_smi, c2_n, d1_smi, c1_n)
        return {
            "viabilityCombo": float(((combo1 + combo2) / 2).squeeze().item()),
            "viabilityMono1": float(mono1.squeeze().item()),
            "viabilityMono2": float(mono2.squeeze().item()),
            "conc1_uM": conc1 * 1e6,
            "conc2_uM": conc2 * 1e6 if conc2 else None,
        }
    return {
        "viabilityMono1": float(mono1.squeeze().item()),
        "conc1_uM": conc1 * 1e6,
    }


# ===================================================================
# API ROUTES
# ===================================================================

@app.route("/")
def serve_frontend():
    frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
    return send_from_directory(frontend_dir, "index.html")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "config": {
            "model_version": CONFIG.get("model_version"),
            "model_path":    CONFIG.get("model_path"),
        },
    })

@app.route("/api/drugs", methods=["GET"])
def api_drugs():
    drugs = get_drugs()
    query = request.args.get("q", "").lower()
    if query:
        drugs = [d for d in drugs if query in d["name"].lower()]
    return jsonify(drugs)

@app.route("/api/cell_lines", methods=["GET"])
def api_cell_lines():
    cells = get_cell_lines()
    query = request.args.get("q", "").lower()
    if query:
        cells = [c for c in cells if query in c["name"].lower()]
    return jsonify(cells)

@app.route("/api/synergy_data", methods=["GET"])
def api_synergy_data():
    summary_path = os.path.join(PROJECT_ROOT, "data", "oneil_summary_idx.csv")
    alt_path     = os.path.join(PROJECT_ROOT, "oneil_summary_idx.csv")
    path = summary_path if os.path.exists(summary_path) else alt_path
    if not os.path.exists(path):
        return jsonify([])

    drugs    = get_drugs()
    cells    = get_cell_lines()
    drug_map = {d["id"]: d["name"] for d in drugs}
    cell_map = {c["id"]: c["name"] for c in cells if "id" in c}

    df    = pd.read_csv(path)
    limit = int(request.args.get("limit", 200))
    records = [
        {
            "drug1":    drug_map.get(int(row.get("drug_row_idx", -1)), "Unknown"),
            "drug2":    drug_map.get(int(row.get("drug_col_idx", -1)), "Unknown"),
            "cellLine": cell_map.get(int(row.get("cell_line_idx", -1)), "Unknown"),
            "loewe":    float(row.get("synergy_loewe", 0)),
            "ri1":      float(row.get("ri_row", 0)),
            "ri2":      float(row.get("ri_col", 0)),
            "fold":     int(row.get("fold", 0)),
        }
        for _, row in df.head(limit).iterrows()
    ]
    return jsonify(records)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Run CombPredict inference.

    JSON body:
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
    """
    try:
        data      = request.get_json(force=True)
        drug1     = data.get("drug1", "").replace("_", " ")
        drug2     = data.get("drug2") or None
        if drug2:
            drug2 = drug2.replace("_", " ")
        cell_line = data.get("cellLine", "")
        model_ver = int(data.get("modelVersion", CONFIG.get("model_version", 2)))
        conc1     = data.get("conc1")
        conc2     = data.get("conc2")
        smiles1   = bool(data.get("smiles1", False))
        smiles2   = bool(data.get("smiles2", False))

        if not drug1:
            return jsonify({"error": "drug1 is required"}), 400
        if not cell_line:
            return jsonify({"error": "cellLine is required"}), 400

        if model_ver == 1:
            result = run_v1(drug1, cell_line, drug2=drug2, smiles1=smiles1, smiles2=smiles2)
        elif model_ver == 2:
            result = run_v2(drug1, cell_line, drug2=drug2, smiles1=smiles1, smiles2=smiles2)
        elif model_ver == 3:
            result = run_v3(drug1, cell_line, drug2=drug2, smiles1=smiles1, smiles2=smiles2)
        elif model_ver == 4:
            if conc1 is None:
                return jsonify({"error": "conc1 is required for model v4"}), 400
            result = run_v4(drug1, float(conc1), cell_line,
                            drug2=drug2, conc2=float(conc2) if conc2 else None,
                            smiles1=smiles1, smiles2=smiles2)
        else:
            return jsonify({"error": f"Unknown model version: {model_ver}"}), 400

        result.update(drug1=drug1, drug2=drug2 or "(mono)",
                      cellLine=cell_line, modelVersion=model_ver)
        return jsonify(result)

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"error": f"Model weights not found: {e}"}), 404
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500


@app.route("/api/batch_predict", methods=["POST"])
def api_batch_predict():
    """
    Batch pairwise predictions.

    JSON body:
    {
        "drugs": ["5-FU", "Cisplatin", "Paclitaxel"],
        "cellLines": ["A549", "MCF7"],
        "modelVersion": 2
    }
    """
    try:
        data       = request.get_json(force=True)
        drugs      = data.get("drugs", [])
        cell_lines = data.get("cellLines", [])
        model_ver  = int(data.get("modelVersion", 2))

        if len(drugs) < 2:
            return jsonify({"error": "At least 2 drugs required"}), 400
        if len(cell_lines) < 1:
            return jsonify({"error": "At least 1 cell line required"}), 400

        results = []
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                for cl in cell_lines:
                    try:
                        if model_ver == 1:
                            pred = run_v1(drugs[i], cl, drug2=drugs[j])
                        elif model_ver == 2:
                            pred = run_v2(drugs[i], cl, drug2=drugs[j])
                        elif model_ver == 3:
                            pred = run_v3(drugs[i], cl, drug2=drugs[j])
                        elif model_ver == 4:
                            pred = run_v4(drugs[i], 1e-6, cl, drug2=drugs[j], conc2=1e-6)
                        else:
                            continue
                        pred.update(drug1=drugs[i], drug2=drugs[j], cellLine=cl)
                        results.append(pred)
                    except Exception as e:
                        results.append({"drug1": drugs[i], "drug2": drugs[j],
                                        "cellLine": cl, "error": str(e)})
        return jsonify(results)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/config", methods=["GET"])
def api_config():
    return jsonify(CONFIG)


@app.route("/api/config", methods=["PUT"])
def api_update_config():
    try:
        data        = request.get_json(force=True)
        config_path = os.path.join(PROJECT_ROOT, "config.yaml")
        global CONFIG
        CONFIG.update(data)
        with open(config_path, "w") as f:
            yaml.dump(CONFIG, f, default_flow_style=False)
        return jsonify({"status": "ok", "config": CONFIG})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/synergy_scores", methods=["POST"])
def api_synergy_scores():
    """
    Run v1/v2/v3 synergy predictions (concentration-independent).

    JSON body:
    {
        "drug1": "oxaliplatin",
        "drug2": "pyronaridine",
        "cellLine": "FaDu",
        "models": [1, 2, 3]
    }
    """
    try:
        data      = request.get_json(force=True)
        drug1     = data.get("drug1", "").replace("_", " ")
        drug2     = data.get("drug2", "").replace("_", " ")
        cell_line = data.get("cellLine", "")
        versions  = data.get("models", [])

        if not drug1 or not drug2 or not cell_line:
            return jsonify({"error": "drug1, drug2, and cellLine required"}), 400

        results = {}
        for v in versions:
            v = int(v)
            try:
                if v == 1:
                    res = run_v1(drug1, cell_line, drug2=drug2)
                    res["modelLabel"] = "MorganMTL"
                elif v == 2:
                    res = run_v2(drug1, cell_line, drug2=drug2)
                    res["modelLabel"] = "BERTaSyn"
                elif v == 3:
                    res = run_v3(drug1, cell_line, drug2=drug2)
                    res["modelLabel"] = "BERTaSyn-A"
                else:
                    continue
                results[str(v)] = res
            except Exception as e:
                results[str(v)] = {"error": str(e), "modelLabel": f"v{v}"}

        return jsonify(results)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ===================================================================
# Cached v4 ensemble loader
# ===================================================================
_V4_CACHE = {}

def _load_v4_models():
    if _V4_CACHE.get("loaded"):
        return _V4_CACHE
    from transformers import RobertaTokenizer, AutoModel, logging as hf_logging
    hf_logging.set_verbosity_error()

    tok            = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    model_path     = CONFIG.get("model_path", "save/model/fold_2.pth")
    chemberta_path = CONFIG.get("chemberta_v4_path", "save/model/fold_2_chemberta.pth")
    cellAE_path    = CONFIG.get("cellAE_v4_path", "save/model/fold_2_cellLineAE.pth")

    import glob
    model_dir  = os.path.dirname(os.path.join(PROJECT_ROOT, model_path))
    fold_files = sorted(glob.glob(os.path.join(model_dir, "fold_[0-9].pth")))

    def _build_member_from_state(model_sd, cell_sd, cb_sd):
        """Build one ensemble member, detecting architecture dims from the state dicts
        so checkpoints with different encoder dimensions all load."""
        model_sd = remove_module_prefix(model_sd)
        cell_sd  = remove_module_prefix(cell_sd)
        in_dim   = model_sd["drug_cell_line_layer.0.weight"].shape[1]   # 1026 or 1794
        cell_out = cell_sd["encoder.3.weight"].shape[0]                 # 256 or 1024
        encoder = AutoModel.from_pretrained(
            "DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
        clAE = CellLineAE(output_dim=cell_out).to(device)
        mtl  = Models.MTLSynergy3(WEIGHTS[0], input_dim=in_dim).to(device)
        clAE.load_state_dict(cell_sd); clAE.eval()
        encoder.load_state_dict(remove_module_prefix(cb_sd), strict=False); encoder.eval()
        mtl.load_state_dict(model_sd); mtl.eval()
        return {"encoder": encoder, "cellLineAE": clAE, "model": mtl}

    ensembles = []
    for fp in fold_files:
        fold_name = os.path.basename(fp).replace(".pth", "")
        cb_path   = os.path.join(model_dir, fold_name + "_chemberta.pth")
        cl_path   = os.path.join(model_dir, fold_name + "_cellLineAE.pth")
        try:
            ck = torch.load(fp, map_location=device)
            if isinstance(ck, dict) and "model" in ck and "chemberta" in ck and "cellline" in ck:
                # ---- self-contained bundle format ----
                member = _build_member_from_state(ck["model"], ck["cellline"], ck["chemberta"])
                member["name"] = fold_name
                ensembles.append(member)
                print(f"Loaded v4 ensemble member (bundle): {fold_name}")
            elif os.path.exists(cb_path) and os.path.exists(cl_path):
                # ---- separate-file format ----
                member = _build_member_from_state(
                    ck,
                    torch.load(cl_path, map_location=device),
                    torch.load(cb_path, map_location=device))
                member["name"] = fold_name
                ensembles.append(member)
                print(f"Loaded v4 ensemble member: {fold_name}")
        except Exception as e:
            print(f"Warning: failed to load fold {fp}: {e}")

    if not ensembles:
        encoder = AutoModel.from_pretrained(
            "DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
        clAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
        mtl  = Models.MTLSynergy3(WEIGHTS[0], input_dim=MTLSynergy_InputDim + 2).to(device)
        for p, m in [(cellAE_path, clAE), (chemberta_path, encoder), (model_path, mtl)]:
            full = os.path.join(PROJECT_ROOT, p) if not os.path.isabs(p) else p
            sd   = torch.load(full, map_location=device)
            m.load_state_dict(remove_module_prefix(sd)); m.eval()
        ensembles.append({"encoder": encoder, "cellLineAE": clAE, "model": mtl, "name": "single"})

    print(f"v4 ensemble: {len(ensembles)} fold(s) loaded")
    _V4_CACHE.update(tokenizer=tok, ensembles=ensembles, loaded=True, num_folds=len(ensembles))
    return _V4_CACHE


def _v4_predict_matrix_batched(cache, d1_smi, d2_smi, cl_feat, c1_norms, c2_norms):
    """
    Vectorized concentration grid sweep.

    Encodes SMILES and cell line ONCE per ensemble fold, then runs a single
    batched MTL forward pass over the full N x M grid.
    This replaces the original nested for-loop that made N*M*E separate calls.

    Returns:
        combo_mat : np.ndarray (N, M)  -- averaged combination viability
        mono1_arr : np.ndarray (N,)    -- drug 1 monotherapy viability
        mono2_arr : np.ndarray (M,)    -- drug 2 monotherapy viability
        std_mat   : np.ndarray (N, M)  -- fold std dev (0 if single fold)
    """
    tok       = cache["tokenizer"]
    ensembles = cache["ensembles"]
    N, M      = len(c1_norms), len(c2_norms)
    NM        = N * M

    # Viability denormalization: defaults to the built-in training constants but can be
    # overridden per-checkpoint via config.yaml (viability_mean / viability_std) so a
    # checkpoint trained with a different label normalization produces correctly-scaled
    # viability instead of a biased surface.
    _vmean = float(CONFIG.get("viability_mean", MEAN_STDS[0][0]))
    _vstd  = float(CONFIG.get("viability_std",  MEAN_STDS[0][1]))
    unnorm = lambda x: x * _vstd + _vmean
    cl_t   = torch.tensor(cl_feat, dtype=torch.float32, device=device)

    # Build concentration grids once (NM, 1)
    grid_c1 = torch.tensor(
        [[c1_norms[i]] for i in range(N) for _ in range(M)],
        dtype=torch.float32, device=device)
    grid_c2 = torch.tensor(
        [[c2_norms[j]] for _ in range(N) for j in range(M)],
        dtype=torch.float32, device=device)

    all_combo, all_mono1, all_mono2 = [], [], []

    for ens in ensembles:
        encoder = ens["encoder"]
        clAE    = ens["cellLineAE"]
        model   = ens["model"]

        with torch.no_grad():
            # Tokenize each drug ONCE per fold
            d1_tok = tok(d1_smi, return_tensors="pt",
                         padding="max_length", truncation=True).to(device)
            d2_tok = tok(d2_smi, return_tensors="pt",
                         padding="max_length", truncation=True).to(device)

            d1_enc = encoder(input_ids=d1_tok["input_ids"],
                             attention_mask=d1_tok["attention_mask"],
                             token_type_ids=torch.zeros_like(d1_tok["input_ids"])
                             ).last_hidden_state[:, 0, :]   # (1, 384)
            d2_enc = encoder(input_ids=d2_tok["input_ids"],
                             attention_mask=d2_tok["attention_mask"],
                             token_type_ids=torch.zeros_like(d2_tok["input_ids"])
                             ).last_hidden_state[:, 0, :]   # (1, 384)

            cl_enc = clAE.encoder(cl_t)
            if cl_enc.dim() == 1:
                cl_enc = cl_enc.unsqueeze(0)               # ensure (1, D)

            # Expand to batch size NM
            d1_batch = d1_enc.expand(NM, -1)
            d2_batch = d2_enc.expand(NM, -1)
            cl_batch = cl_enc.expand(NM, -1)

            # One forward pass for each direction
            mono_12, combo_12 = model(d1_batch, grid_c1, d2_batch, grid_c2, cl_batch)
            mono_21, combo_21 = model(d2_batch, grid_c2, d1_batch, grid_c1, cl_batch)

        combo = unnorm((combo_12 + combo_21) / 2).cpu().numpy().reshape(N, M)
        m1    = unnorm(mono_12).cpu().numpy().reshape(N, M)
        m2    = unnorm(mono_21).cpu().numpy().reshape(N, M)

        all_combo.append(combo)
        all_mono1.append(m1[:, 0])   # drug 1 alone at each c1 (lowest c2 column)
        all_mono2.append(m2[0, :])   # drug 2 alone at each c2 (lowest c1 row)

    combo_mat = np.mean(all_combo, axis=0)
    mono1_arr = np.mean(all_mono1, axis=0)
    mono2_arr = np.mean(all_mono2, axis=0)
    std_mat   = np.std(all_combo,  axis=0) if len(all_combo) > 1 else np.zeros((N, M))

    return combo_mat, mono1_arr, mono2_arr, std_mat


@app.route("/api/matrix", methods=["POST"])
def api_matrix():
    """
    Sweep a concentration grid and return viability matrix (vectorized).

    JSON body:
    {
        "drug1": "oxaliplatin",
        "drug2": "pyronaridine",
        "cellLine": "FaDu",
        "concs1": [1e-8, 1e-7, 1e-6, 1e-5, 1e-4],
        "concs2": [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    }
    """
    try:
        data       = request.get_json(force=True)
        drug1_name = data.get("drug1", "")
        drug2_name = data.get("drug2", "")
        cell_line  = data.get("cellLine", "")
        concs1     = data.get("concs1", [])
        concs2     = data.get("concs2", [])

        if not drug1_name or not drug2_name or not cell_line:
            return jsonify({"error": "drug1, drug2, and cellLine are required"}), 400
        if not concs1 or not concs2:
            return jsonify({"error": "concs1 and concs2 arrays are required"}), 400
        if any(c <= 0 for c in concs1 + concs2):
            return jsonify({"error": "All concentration values must be positive (> 0)"}), 400

        cache = _load_v4_models()

        # Resolve SMILES
        mapping = pd.read_csv(
            os.path.join(PROJECT_ROOT, "data", "ALMANAC_names.csv"),
            delimiter="\t", dtype={"NSC": str, "Name": str}
        )
        mapping["NSC"] = mapping["NSC"].str.strip()
        mapping = mapping.groupby("NSC")["Name"].apply(list).to_dict()

        def _get_smi(name):
            r = get_smiles_almanac(name, {}, mapping)
            if r is None or r[1] is None:
                r = (name, get_smiles(name, {}))
            return r

        d1_smi = _get_smi(drug1_name)
        d2_smi = _get_smi(drug2_name)

        if d1_smi[1] is None:
            return jsonify({"error": f"SMILES not found for {drug1_name}"}), 400
        if d2_smi[1] is None:
            return jsonify({"error": f"SMILES not found for {drug2_name}"}), 400

        cl_feat = prepareCellLine(cell_line)

        def norm_conc(c, key):
            m, s = _conc_stats(key)
            return (np.log10(max(c, 1e-15)) - m) / s

        c1_norms = [norm_conc(c, "row") for c in concs1]
        c2_norms = [norm_conc(c, "col") for c in concs2]

        # Single vectorized call -- no more nested loops
        combo_mat, mono1_arr, mono2_arr, std_mat = _v4_predict_matrix_batched(
            cache, d1_smi[1], d2_smi[1], cl_feat, c1_norms, c2_norms
        )

        return jsonify({
            "matrix":     [[round(v, 5) for v in row] for row in combo_mat.tolist()],
            "std_matrix": [[round(v, 5) for v in row] for row in std_mat.tolist()],
            "mono1":      [round(v, 5) for v in mono1_arr.tolist()],
            "mono2":      [round(v, 5) for v in mono2_arr.tolist()],
            "concs1_uM":  [c * 1e6 for c in concs1],
            "concs2_uM":  [c * 1e6 for c in concs2],
            "drug1":      drug1_name,
            "drug2":      drug2_name,
            "cellLine":   cell_line,
            "numFolds":   cache.get("num_folds", 1),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ===================================================================
# Design of Experiment (DOE) endpoint
# ===================================================================

# ---------- DOE: dose-selection algorithms --------------------------

def _alg_greedy_select(axis_len, n_select, axis_scores):
    """Greedy pick with spacing: used by model-guided and Bayesian."""
    scores_1d = axis_scores.copy()
    selected = set()
    min_gap = max(1, axis_len // (n_select + 1))
    avail = np.ones(axis_len, dtype=bool)
    for _ in range(n_select):
        masked = np.where(avail, scores_1d, -np.inf)
        if np.all(np.isinf(masked)):
            unused = [i for i in range(axis_len) if i not in selected]
            if not unused:
                break
            idx = unused[int(np.argmax(scores_1d[unused]))]
        else:
            idx = int(np.argmax(masked))
        selected.add(idx)
        lo = max(0, idx - min_gap)
        hi = min(axis_len, idx + min_gap + 1)
        avail[lo:hi] = False
    return sorted(selected)


def _alg_model_guided(score_2d, fine1, fine2, combo_rows, combo_cols):
    """Algorithm: Space-filling + Model-guided hybrid.
    Projects 2-D score to each axis and greedily selects with spacing."""
    row_scores = np.mean(score_2d, axis=1)
    col_scores = np.mean(score_2d, axis=0)
    sel_rows = _alg_greedy_select(len(fine1), combo_rows, row_scores)
    sel_cols = _alg_greedy_select(len(fine2), combo_cols, col_scores)
    return sel_rows, sel_cols


def _alg_bayesian(score_2d, std_fine, combo_fine, fine1, fine2,
                  combo_rows, combo_cols, n_iter=3):
    """Algorithm: Bayesian Optimal Experimental Design.
    Iterative: pick best point by EI-like acquisition, mask neighbourhood,
    update pseudo-posterior (increase certainty near selected points)."""
    N1, N2 = len(fine1), len(fine2)
    # Acquisition function: score + exploration bonus from uncertainty
    acq = score_2d.copy()
    pseudo_std = std_fine.copy()
    all_sel = set()  # set of (i, j) 2-D indices

    n_total = combo_rows * combo_cols
    # Pick 2-D points directly, then project to axes
    min_gap_r = max(1, N1 // (combo_rows + 1))
    min_gap_c = max(1, N2 // (combo_cols + 1))

    for iteration in range(n_iter):
        # Acquisition = score + beta * uncertainty (UCB-like)
        beta = 1.0 / (iteration + 1)  # decreasing exploration
        current_acq = acq + beta * (pseudo_std / (pseudo_std.max() + 1e-12))

        # Greedy sequential selection in 2-D
        avail = np.ones((N1, N2), dtype=bool)
        for (si, sj) in all_sel:
            r_lo, r_hi = max(0, si - min_gap_r), min(N1, si + min_gap_r + 1)
            c_lo, c_hi = max(0, sj - min_gap_c), min(N2, sj + min_gap_c + 1)
            avail[r_lo:r_hi, c_lo:c_hi] = False

        n_pick = max(1, n_total // n_iter)
        for _ in range(n_pick):
            masked = np.where(avail, current_acq, -np.inf)
            if np.all(np.isinf(masked)):
                break
            flat_idx = int(np.argmax(masked))
            ri, ci = divmod(flat_idx, N2)
            all_sel.add((ri, ci))
            r_lo = max(0, ri - min_gap_r)
            r_hi = min(N1, ri + min_gap_r + 1)
            c_lo = max(0, ci - min_gap_c)
            c_hi = min(N2, ci + min_gap_c + 1)
            avail[r_lo:r_hi, c_lo:c_hi] = False
            # Pseudo-posterior update: reduce uncertainty near selected
            pseudo_std[r_lo:r_hi, c_lo:c_hi] *= 0.5

    # Project selected 2-D points to axis indices
    sel_row_set = sorted({r for r, c in all_sel})
    sel_col_set = sorted({c for r, c in all_sel})

    # Trim/expand to exact combo_rows/cols
    def _trim_expand(selected, n_need, n_total, axis_scores):
        if len(selected) == n_need:
            return selected
        if len(selected) > n_need:
            # Keep the ones with highest axis score
            scored = [(idx, axis_scores[idx]) for idx in selected]
            scored.sort(key=lambda x: -x[1])
            return sorted([s[0] for s in scored[:n_need]])
        # Need more — fill from greedy
        remaining = [i for i in range(n_total) if i not in set(selected)]
        remaining.sort(key=lambda i: -axis_scores[i])
        selected = list(selected) + remaining[:n_need - len(selected)]
        return sorted(selected)

    row_scores = np.mean(score_2d, axis=1)
    col_scores = np.mean(score_2d, axis=0)
    sel_rows = _trim_expand(sel_row_set, combo_rows, N1, row_scores)
    sel_cols = _trim_expand(sel_col_set, combo_cols, N2, col_scores)
    return sel_rows, sel_cols


def _alg_bayesian_coverage(score_2d, std_fine, fine1, fine2,
                           combo_rows, combo_cols, lam=1.0, length=0.25):
    """Coverage-constrained Bayesian acquisition.

    Greedy UCB acquisition with a pairwise distance penalty in normalized
    log-concentration space. At each step the effective acquisition of a
    candidate is its UCB value minus lam times the largest proximity kernel
    to any already-selected point, so selections repel each other and spread
    across the dose grid instead of collapsing into a cluster. The number of
    distinct points requested is combo_rows*combo_cols; the selected 2-D set
    is then projected to axis indices and trimmed/expanded to the budget.
    """
    s = score_2d - score_2d.min()
    s = s / (s.max() + 1e-12)
    u = std_fine / (std_fine.max() + 1e-12)
    beta = 0.5                                          # exploration weight (fixed UCB)
    ucb = s + beta * u                                  # base acquisition, ~[0, 1.5]
    row_ucb = ucb.mean(axis=1)                          # axis-projected acquisition
    col_ucb = ucb.mean(axis=0)

    def _pick_axis(values, fine, n_need):
        """Greedy UCB + maximin distance reward on one axis (normalized
        log-concentration), guaranteeing n_need spread indices."""
        lf = np.log10(np.asarray(fine))
        coord = (lf - lf.min()) / (np.ptp(lf) + 1e-12)
        v = values - values.min(); v = v / (v.max() + 1e-12)
        sel = [int(np.argmax(v))]
        while len(sel) < n_need:
            mindist = np.min(np.abs(coord[:, None] - coord[None, sel]), axis=1)
            eff = v + lam * mindist                     # UCB + coverage reward
            for a in sel:
                eff[a] = -np.inf
            sel.append(int(np.argmax(eff)))
        return sorted(sel)

    sel_rows = _pick_axis(row_ucb, fine1, combo_rows)
    sel_cols = _pick_axis(col_ucb, fine2, combo_cols)
    return sel_rows, sel_cols


def _alg_info_theoretic(std_fine, fine1, fine2, combo_rows, combo_cols, length=0.3):
    """Information-theoretic selector (greedy ensemble-variance reduction).

    Greedy active learning that, at each step, adds the index giving the largest summed
    reduction in predicted ensemble variance. Variance is modelled per axis by a Gaussian
    process whose marginal variance equals the (axis-projected) ensemble variance and whose
    correlation is an RBF in normalized log-concentration space. The greedy step maximizes
    sum_j C[j,c]^2 / C[c,c] (total posterior-variance reduction) and applies the rank-1 GP
    downdate, which is the D-optimal / maximum-information criterion for this surrogate.
    """
    def pick_axis(var_axis, fine, n_need):
        N = len(fine)
        lf = np.log10(np.asarray(fine))
        coord = (lf - lf.min()) / (np.ptp(lf) + 1e-12)
        v = np.asarray(var_axis, dtype=float)
        v = v / (v.max() + 1e-12) + 1e-6
        # Heteroscedastic RBF prior covariance: marginal variance = ensemble variance.
        d2 = (coord[:, None] - coord[None, :])**2
        C = np.sqrt(np.outer(v, v)) * np.exp(-d2 / (2 * length**2))
        sel = []
        for _ in range(n_need):
            diag = np.clip(np.diag(C), 1e-12, None)
            gain = (C**2).sum(axis=0) / diag       # summed variance reduction per candidate
            for s in sel:
                gain[s] = -np.inf
            c = int(np.argmax(gain))
            sel.append(c)
            C = C - np.outer(C[:, c], C[:, c]) / C[c, c]   # rank-1 GP downdate
        return sorted(sel)

    row_var = np.asarray(std_fine).mean(axis=1)**2 if std_fine.ndim == 2 else np.asarray(std_fine)**2
    col_var = np.asarray(std_fine).mean(axis=0)**2 if std_fine.ndim == 2 else np.asarray(std_fine)**2
    sel_rows = pick_axis(row_var, fine1, combo_rows)
    sel_cols = pick_axis(col_var, fine2, combo_cols)
    return sel_rows, sel_cols


def _alg_imse_gp(combo_fine, fine1, fine2, combo_rows, combo_cols,
                 length=0.25, nugget=1e-6, curv_power=2.0 / 3.0,
                 use_curvature=True):
    """Integrated-variance (IMSE) acquisition — GP-coupled, reconstruction-optimal.

    Greedy Active-Learning-Cohn (ALC) selection under a *stationary* separable GP
    whose posterior over a tensor-product (grid) design factorizes by axis
    (Kronecker structure: Cov = K1 (x) K2 - M1 (x) M2, where Mk is the explained
    covariance of axis k). For fixed per-axis budgets the integrated mean-squared
    error decomposes as

        IMSE = k0^2 * N1 * N2  -  E1 * E2 ,   Ek = sum_x ( k0 - v_k(x) )

    so minimizing IMSE is equivalent to maximizing each axis's *explained variance*
    Ek independently — the 2-D grid problem decouples into two 1-D greedy ALC passes.

    The two ways this differs from `info_theoretic` (and why it is meant to beat
    coverage baselines on the metric they are scored by):

      (1) The prior is the *stationary* interpolation kernel later used for
          reconstruction (co-design of selector and interpolator), NOT the model's
          uncalibrated ensemble variance. The acquisition loss and the evaluation
          loss are therefore the same objective.
      (2) Optional de-Boor curvature weighting: weighting the integrand by the
          marginal surface curvature |d2 f|^curv_power makes the realized knot
          density track curvature^(1/3) -- the L2-optimal density for piecewise-
          linear interpolation (de Boor, 1978) -- and allocates resolution
          anisotropically toward the steeper axis.

    Greedy step (per axis), maintaining posterior covariance C (init = prior K):
        gain(c) = sum_i  w_i * C[i,c]^2 / C[c,c]          # weighted IMSE reduction
        c*      = argmax_c gain(c)
        C       <- C - C[:,c*] C[c*,:] / C[c*,c*]         # rank-1 ALC downdate

    Cost: O(n_need * N^2) per axis (N = len(fine grid)); negligible vs inference.
    """
    cf = np.asarray(combo_fine, dtype=float)

    def axis_weight(curv_1d):
        w = np.abs(np.asarray(curv_1d, dtype=float)) ** curv_power
        w = w / (w.mean() + 1e-12)        # mean-1
        return 0.05 + 0.95 * w            # floor so flat regions stay covered

    def pick_axis(fine, n_need, w_axis):
        N = len(fine)
        n_need = int(min(n_need, N))
        lf = np.log10(np.asarray(fine, dtype=float))
        coord = (lf - lf.min()) / (np.ptp(lf) + 1e-12)     # normalized log-conc in [0,1]
        d2 = (coord[:, None] - coord[None, :]) ** 2
        C = np.exp(-d2 / (2.0 * length ** 2)) + nugget * np.eye(N)
        w = w_axis if w_axis is not None else np.ones(N)
        sel = []
        for _ in range(n_need):
            diag = np.clip(np.diag(C), 1e-12, None)
            gain = (w[:, None] * C ** 2).sum(axis=0) / diag    # sum_i w_i C[i,c]^2 / C[c,c]
            for s in sel:
                gain[s] = -np.inf
            c = int(np.argmax(gain))
            sel.append(c)
            C = C - np.outer(C[:, c], C[:, c]) / C[c, c]       # rank-1 GP downdate
        return sorted(sel)

    w_r = w_c = None
    if use_curvature and cf.ndim == 2 and cf.shape == (len(fine1), len(fine2)):
        # marginal second differences along each axis (de-Boor density driver)
        curv_r = np.abs(np.gradient(np.gradient(cf, axis=0), axis=0)).mean(axis=1)
        curv_c = np.abs(np.gradient(np.gradient(cf, axis=1), axis=1)).mean(axis=0)
        w_r, w_c = axis_weight(curv_r), axis_weight(curv_c)

    sel_rows = pick_axis(fine1, combo_rows, w_r)
    sel_cols = pick_axis(fine2, combo_cols, w_c)
    return sel_rows, sel_cols


def _alg_lhs(fine1, fine2, combo_rows, combo_cols):
    """Algorithm: Latin Hypercube Sampling on dose space.
    Model-agnostic — purely space-filling."""
    N1, N2 = len(fine1), len(fine2)
    # Divide each axis into n equal strata, pick one random index per stratum
    def _lhs_indices(n_pts, axis_len):
        strata = np.linspace(0, axis_len - 1, n_pts + 1)
        indices = []
        for k in range(n_pts):
            lo = int(np.ceil(strata[k]))
            hi = int(np.floor(strata[k + 1]))
            if hi < lo:
                hi = lo
            indices.append(int(np.clip(np.random.randint(lo, hi + 1), 0, axis_len - 1)))
        return sorted(set(indices)) if len(set(indices)) == n_pts else \
               sorted(np.round(np.linspace(0, axis_len - 1, n_pts)).astype(int).tolist())

    np.random.seed(42)  # reproducible
    sel_rows = _lhs_indices(combo_rows, N1)
    sel_cols = _lhs_indices(combo_cols, N2)
    return sel_rows, sel_cols


def _alg_uniform(fine1, fine2, combo_rows, combo_cols):
    """Algorithm: Uniform grid — evenly spaced indices."""
    sel_rows = np.round(np.linspace(0, len(fine1) - 1, combo_rows)).astype(int).tolist()
    sel_cols = np.round(np.linspace(0, len(fine2) - 1, combo_cols)).astype(int).tolist()
    return sel_rows, sel_cols


def _sobol_axis(N, m, dim, seed=42):
    """Deterministic low-discrepancy pick of m distinct indices in [0, N-1].

    Uses scipy's Sobol sequence (a true low-discrepancy generator) and maps it to
    distinct grid indices, guaranteeing both endpoints so coverage is never lost.
    On short axes (N ~ 5-7) any low-discrepancy sequence reduces to a near-uniform
    spread; the previous van der Corput implementation degenerated here (it could
    drop the top dose entirely, e.g. picking [0,1,2,3] from a 5-level axis), which
    is the bug that made the paper's Sobol baseline collapse at small budgets.
    """
    m = int(min(m, N))
    if m <= 1:
        return [0] if m == 1 else []
    # endpoints always included for guaranteed coverage
    chosen = {0, N - 1}
    try:
        from scipy.stats import qmc
        pts = qmc.Sobol(d=1, scramble=True, seed=seed + dim).random(max(8, 4 * m)).ravel()
        for p in pts:
            if len(chosen) >= m:
                break
            chosen.add(int(min(N - 1, p * N)))
    except Exception:
        pass
    # top up deterministically with a uniform spread if collisions left us short
    if len(chosen) < m:
        for idx in np.round(np.linspace(0, N - 1, m)).astype(int):
            chosen.add(int(idx))
            if len(chosen) >= m:
                break
    return sorted(chosen)[:m]


def _alg_sobol(fine1, fine2, combo_rows, combo_cols):
    """Algorithm: Sobol quasi-random sequence — low-discrepancy space-filling.

    Backed by scipy.stats.qmc.Sobol with a fixed seed (deterministic) and
    endpoint-guaranteed mapping; robust at the short axis lengths used here.
    """
    sel_rows = _sobol_axis(len(fine1), combo_rows, dim=0)
    sel_cols = _sobol_axis(len(fine2), combo_cols, dim=1)
    return sel_rows, sel_cols


def _alg_minimax(combo_fine, std_fine, fine1, fine2, combo_rows, combo_cols):
    """Algorithm: Minimax — minimize the maximum prediction uncertainty.
    Selects doses that best cover the high-uncertainty regions."""
    N1, N2 = len(fine1), len(fine2)
    # Use std as proxy; select doses that minimize the worst-case gap
    # Greedy: repeatedly pick the index farthest from any selected index
    def _maximin_1d(n_pts, axis_len, axis_std):
        selected = [int(np.argmax(axis_std))]  # start with highest uncertainty
        for _ in range(n_pts - 1):
            dists = np.full(axis_len, np.inf)
            for s in selected:
                dists = np.minimum(dists, np.abs(np.arange(axis_len) - s))
            # Weight by uncertainty
            weighted = dists * (axis_std / (axis_std.max() + 1e-12) + 0.5)
            for s in selected:
                weighted[s] = -1
            selected.append(int(np.argmax(weighted)))
        return sorted(selected)

    row_std = np.mean(std_fine, axis=1)
    col_std = np.mean(std_fine, axis=0)
    sel_rows = _maximin_1d(combo_rows, N1, row_std)
    sel_cols = _maximin_1d(combo_cols, N2, col_std)
    return sel_rows, sel_cols


# Mapping of algorithm names to functions and metadata
DOE_ALGORITHMS = {
    "bayesian":     {"label": "Bayesian Optimal", "fn": "bayesian"},
    "bayesian_coverage": {"label": "Bayesian (coverage-constrained)", "fn": "bayesian_coverage"},
    "info_theoretic": {"label": "Information-theoretic (variance reduction)", "fn": "info_theoretic"},
    "imse_gp":      {"label": "Integrated-variance (GP, reconstruction-optimal)", "fn": "imse_gp"},
    "model_guided": {"label": "Model-guided Hybrid", "fn": "model_guided"},
    "lhs":          {"label": "Latin Hypercube", "fn": "lhs"},
    "uniform":      {"label": "Uniform Grid", "fn": "uniform"},
    "sobol":        {"label": "Sobol Sequence", "fn": "sobol"},
    "minimax":      {"label": "Minimax (Uncertainty)", "fn": "minimax"},
}


# ---------- DOE helper: build plate from selected indices -----------
def _doe_build_plate(sel_rows, sel_cols, fine1, fine2,
                     combo_fine, std_fine, bliss_fine, hsa_fine,
                     mono1_fine, mono2_fine,
                     cache, d1_smi, d2_smi, cl_feat, norm_conc,
                     n_ctrl_row, n_ctrl_col, n_blank,
                     rows, cols, total_wells, tolerance,
                     combo_rows, combo_cols,
                     objective_name, algorithm_name):
    """Given selected row/col indices, predict on the grid, build plate,
    allocate replicates, and compute metrics."""

    d1_concs = fine1[sel_rows].tolist()
    d2_concs = fine2[sel_cols].tolist()

    # Replicate allocation
    sub_std   = std_fine[np.ix_(sel_rows, sel_cols)]
    sub_bliss = bliss_fine[np.ix_(sel_rows, sel_cols)]
    combo_well_count = combo_rows * combo_cols
    ctrl_well_count  = (n_ctrl_col * cols) + (n_ctrl_row * rows) \
                       - (n_ctrl_col * n_ctrl_row) + n_blank
    remaining = total_wells - combo_well_count - ctrl_well_count

    rep_score = sub_std / (sub_std.max() + 1e-12) + \
                0.5 * np.clip(sub_bliss, 0, None) / (np.abs(sub_bliss).max() + 1e-12)
    rep_order = np.argsort(rep_score.flatten())[::-1]

    replicate_map = np.ones((combo_rows, combo_cols), dtype=int)
    extra = max(0, remaining)
    for k in range(min(extra, len(rep_order))):
        ri, ci = divmod(int(rep_order[k]), combo_cols)
        replicate_map[ri, ci] += 1

    # Predict on selected grid
    c1_sel_norms = [norm_conc(c, "row") for c in d1_concs]
    c2_sel_norms = [norm_conc(c, "col") for c in d2_concs]
    combo_sel, mono1_sel, mono2_sel, std_sel = _v4_predict_matrix_batched(
        cache, d1_smi, d2_smi, cl_feat, c1_sel_norms, c2_sel_norms
    )
    bliss_sel = np.outer(mono1_sel, mono2_sel) - combo_sel
    hsa_sel   = np.minimum.outer(mono1_sel, mono2_sel) - combo_sel

    # Build plate layout
    row_labels = [chr(65 + i) for i in range(rows)]
    col_labels = [str(j + 1) for j in range(cols)]
    plate = []
    for ri in range(rows):
        for ci in range(cols):
            well = {"row": ri, "col": ci,
                    "label": f"{row_labels[ri]}{col_labels[ci]}"}
            if n_ctrl_col > 0 and ri < n_ctrl_col:
                if n_ctrl_row > 0 and ci < n_ctrl_row:
                    well.update(type="blank", conc1=0, conc2=0)
                elif ci - n_ctrl_row < combo_cols:
                    well.update(type="mono2", conc1=0,
                                conc2=d2_concs[ci - n_ctrl_row])
                else:
                    well.update(type="blank", conc1=0, conc2=0)
            elif n_ctrl_row > 0 and ci < n_ctrl_row:
                d1_idx = ri - n_ctrl_col
                if 0 <= d1_idx < combo_rows:
                    well.update(type="mono1", conc1=d1_concs[d1_idx], conc2=0)
                else:
                    well.update(type="blank", conc1=0, conc2=0)
            else:
                d1_idx = ri - n_ctrl_col
                d2_idx = ci - n_ctrl_row
                if 0 <= d1_idx < combo_rows and 0 <= d2_idx < combo_cols:
                    well.update(
                        type="combo",
                        conc1=d1_concs[d1_idx], conc2=d2_concs[d2_idx],
                        viability=round(float(combo_sel[d1_idx, d2_idx]), 5),
                        std=round(float(std_sel[d1_idx, d2_idx]), 5),
                        bliss=round(float(bliss_sel[d1_idx, d2_idx]), 5),
                        hsa=round(float(hsa_sel[d1_idx, d2_idx]), 5),
                        replicates=int(replicate_map[d1_idx, d2_idx]),
                    )
                else:
                    well.update(type="blank", conc1=0, conc2=0)
            plate.append(well)

    combo_wells = [w for w in plate if w["type"] == "combo"]
    syn_wells   = [w for w in combo_wells if w.get("bliss", 0) > 0.05]
    best_well   = min(combo_wells, key=lambda w: w.get("viability", 1),
                      default=None)

    viabs   = [w["viability"] for w in combo_wells]
    blisses = [w["bliss"]     for w in combo_wells]
    hsas    = [w["hsa"]       for w in combo_wells]
    stds_l  = [w["std"]       for w in combo_wells]
    metrics = {
        "meanViability":    round(float(np.mean(viabs)), 5),
        "minViability":     round(float(np.min(viabs)), 5),
        "meanBliss":        round(float(np.mean(blisses)), 5),
        "maxBliss":         round(float(np.max(blisses)), 5),
        "meanHSA":          round(float(np.mean(hsas)), 5),
        "maxHSA":           round(float(np.max(hsas)), 5),
        "meanStd":          round(float(np.mean(stds_l)), 5),
        "maxStd":           round(float(np.max(stds_l)), 5),
        "synergisticWells": len(syn_wells),
        "surfaceCoverage":  round(float(np.std(viabs)), 5),
        "doseSpread1":      round(float(np.log10(
            max(d1_concs) / (min(d1_concs) + 1e-20))), 2),
        "doseSpread2":      round(float(np.log10(
            max(d2_concs) / (min(d2_concs) + 1e-20))), 2),
    }

    return {
        "objective":    objective_name,
        "algorithm":    algorithm_name,
        "plate":        plate,
        "d1Concs":      d1_concs,
        "d2Concs":      d2_concs,
        "d1Concs_uM":   [c * 1e6 for c in d1_concs],
        "d2Concs_uM":   [c * 1e6 for c in d2_concs],
        "matrix":       [[round(v, 5) for v in row]
                         for row in combo_sel.tolist()],
        "std_matrix":   [[round(v, 5) for v in row]
                         for row in std_sel.tolist()],
        "bliss_matrix": [[round(v, 5) for v in row]
                         for row in bliss_sel.tolist()],
        "hsa_matrix":   [[round(v, 5) for v in row]
                         for row in hsa_sel.tolist()],
        "mono1":        [round(v, 5) for v in mono1_sel.tolist()],
        "mono2":        [round(v, 5) for v in mono2_sel.tolist()],
        "replicates":   replicate_map.tolist(),
        "metrics":      metrics,
        "summary": {
            "totalWells":       total_wells,
            "comboWells":       combo_well_count,
            "monoD1Wells":      n_ctrl_row * combo_rows if n_ctrl_row else 0,
            "monoD2Wells":      n_ctrl_col * combo_cols if n_ctrl_col else 0,
            "blankWells":       n_blank,
            "replicateWells":   int(np.sum(replicate_map) - combo_well_count),
            "synergisticWells": len(syn_wells),
            "bestWell":         best_well["label"] if best_well else None,
            "bestViability":    round(best_well["viability"], 3)
                                if best_well else None,
            "tolerance":        tolerance * 100,
        },
    }


@app.route("/api/doe", methods=["POST"])
def api_doe():
    """
    Design of Experiment using v4 model predictions.
    Accepts multiple objectives, algorithms, and dose spacing types.

    JSON body:
    {
        "drug1": "oxaliplatin", "drug2": "pyronaridine", "cellLine": "FaDu",
        "rows": 8, "cols": 12,
        "concRange1": [1e-9, 1e-4], "concRange2": [1e-9, 1e-4],
        "tolerance": 10,
        "objectives":  ["balanced","synergy"],
        "algorithms":  ["model_guided","bayesian"],
        "doseSpacing": "log",
        "dilutionRatio": 3,
        "controlWells": "auto"
    }
    """
    try:
        data = request.get_json(force=True)
        drug1_name = data.get("drug1", "")
        drug2_name = data.get("drug2", "")
        cell_line  = data.get("cellLine", "")
        rows       = int(data.get("rows", 8))
        cols       = int(data.get("cols", 12))
        range1     = data.get("concRange1", [1e-9, 1e-4])
        range2     = data.get("concRange2", [1e-9, 1e-4])
        tolerance  = float(data.get("tolerance", 10)) / 100.0
        spacing    = data.get("doseSpacing", "log")
        dil_ratio  = float(data.get("dilutionRatio", 3))
        ctrl_mode  = data.get("controlWells", "auto")

        # Objectives
        objectives = data.get("objectives", None)
        if objectives is None:
            obj_single = data.get("objective", "balanced")
            objectives = [obj_single] if isinstance(obj_single, str) else obj_single
        if not objectives:
            objectives = ["balanced"]

        VALID_OBJECTIVES = {
            "balanced", "synergy", "surface",
            "uncertainty", "maxkill", "doptimal",
        }
        # Optional custom weight vector: a dict with keys
        # bliss/grad/std/kill/fisher enables the "custom" objective.
        custom_weights = data.get("customWeights", None)
        if custom_weights is not None:
            VALID_OBJECTIVES = VALID_OBJECTIVES | {"custom"}
        for o in objectives:
            if o not in VALID_OBJECTIVES:
                return jsonify({"error":
                    f"Unknown objective: {o}. Valid: "
                    f"{', '.join(sorted(VALID_OBJECTIVES))}"}), 400

        # Algorithms
        algorithms = data.get("algorithms", None)
        if algorithms is None:
            algorithms = ["model_guided"]
        if not algorithms:
            algorithms = ["model_guided"]

        for a in algorithms:
            if a not in DOE_ALGORITHMS:
                return jsonify({"error":
                    f"Unknown algorithm: {a}. Valid: "
                    f"{', '.join(sorted(DOE_ALGORITHMS.keys()))}"}), 400

        if not drug1_name or not drug2_name or not cell_line:
            return jsonify({"error":
                "drug1, drug2, and cellLine are required"}), 400
        if rows < 2 or cols < 2:
            return jsonify({"error": "Plate must be at least 2x2"}), 400
        if len(range1) != 2 or len(range2) != 2:
            return jsonify({"error":
                "concRange1/2 must be [min, max]"}), 400
        if range1[0] <= 0 or range1[1] <= 0 or \
           range2[0] <= 0 or range2[1] <= 0:
            return jsonify({"error":
                "All concentration range values must be > 0"}), 400

        total_wells = rows * cols

        # ---- control wells ----
        if ctrl_mode == "none":
            n_ctrl_row, n_ctrl_col, n_blank = 0, 0, 0
        elif ctrl_mode == "auto":
            n_ctrl_col, n_ctrl_row, n_blank = 1, 1, 2
        else:
            n_ctrl_col, n_ctrl_row = 1, 1
            n_blank = max(0, int(ctrl_mode))

        combo_rows = rows - n_ctrl_col
        combo_cols = cols - n_ctrl_row
        if combo_rows < 2 or combo_cols < 2:
            return jsonify({"error":
                "Not enough wells for combinations after controls"}), 400

        # ---- resolve drugs & cell line ----
        cache = _load_v4_models()
        mapping = pd.read_csv(
            os.path.join(PROJECT_ROOT, "data", "ALMANAC_names.csv"),
            delimiter="\t", dtype={"NSC": str, "Name": str}
        )
        mapping["NSC"] = mapping["NSC"].str.strip()
        mapping = mapping.groupby("NSC")["Name"].apply(list).to_dict()

        def _get_smi(name):
            r = get_smiles_almanac(name, {}, mapping)
            if r is None or r[1] is None:
                r = (name, get_smiles(name, {}))
            return r

        d1_smi = _get_smi(drug1_name)
        d2_smi = _get_smi(drug2_name)
        if d1_smi[1] is None:
            return jsonify({"error":
                f"SMILES not found for {drug1_name}"}), 400
        if d2_smi[1] is None:
            return jsonify({"error":
                f"SMILES not found for {drug2_name}"}), 400
        cl_feat = prepareCellLine(cell_line)

        def norm_conc(c, key):
            m, s = _conc_stats(key)
            return (np.log10(max(c, 1e-15)) - m) / s

        # ---- Fine candidate grid (dose spacing) ----
        N_FINE = max(60, 6 * max(combo_rows, combo_cols))

        def _make_fine_grid(lo, hi, n, spacing_type, ratio):
            if spacing_type == "linear":
                return np.linspace(lo, hi, n)
            elif spacing_type == "sqrt":
                return np.sqrt(np.linspace(lo**2, hi**2, n))
            elif spacing_type == "fibonacci":
                fibs = [1, 1]
                while len(fibs) < n:
                    fibs.append(fibs[-1] + fibs[-2])
                fibs = np.array(fibs[:n], dtype=float)
                fibs = (fibs - fibs.min()) / (fibs.max() - fibs.min() + 1e-15)
                llo, lhi = np.log10(lo), np.log10(hi)
                return np.power(10, llo + fibs * (lhi - llo))
            elif spacing_type.startswith("serial"):
                r = ratio
                if spacing_type == "serial2":   r = 2
                elif spacing_type == "serial3": r = 3
                elif spacing_type == "serial10":r = 10
                concs = [hi]
                for _ in range(n - 1):
                    nxt = concs[-1] / r
                    if nxt < lo * 0.1:
                        nxt = lo
                    concs.append(nxt)
                arr = np.array(sorted(set(concs)))
                if len(arr) < n:
                    extra = np.logspace(np.log10(lo), np.log10(hi),
                                        n - len(arr) + 2)
                    arr = np.unique(np.concatenate([arr, extra]))
                if len(arr) > n:
                    idx = np.round(np.linspace(
                        0, len(arr) - 1, n)).astype(int)
                    arr = arr[idx]
                return arr[:n]
            else:  # log
                return np.logspace(np.log10(lo), np.log10(hi), n)

        fine1 = _make_fine_grid(range1[0], range1[1], N_FINE,
                                spacing, dil_ratio)
        fine2 = _make_fine_grid(range2[0], range2[1], N_FINE,
                                spacing, dil_ratio)

        c1_norms_fine = [norm_conc(c, "row") for c in fine1]
        c2_norms_fine = [norm_conc(c, "col") for c in fine2]

        combo_fine, mono1_fine, mono2_fine, std_fine = \
            _v4_predict_matrix_batched(
                cache, d1_smi[1], d2_smi[1], cl_feat,
                c1_norms_fine, c2_norms_fine)

        # ---- Pre-compute shared features ----
        grad_r = np.gradient(combo_fine, axis=0)
        grad_c = np.gradient(combo_fine, axis=1)
        grad_mag = np.sqrt(grad_r**2 + grad_c**2)
        grad_mag = grad_mag / (grad_mag.max() + 1e-12)

        bliss_fine = np.outer(mono1_fine, mono2_fine) - combo_fine
        hsa_fine   = np.minimum.outer(mono1_fine, mono2_fine) - combo_fine
        std_norm   = std_fine / (std_fine.max() + 1e-12)

        kill_score = 1.0 - combo_fine
        kill_score = kill_score / (kill_score.max() + 1e-12)

        fisher = (grad_mag**2) / (std_fine**2 + 1e-12)
        fisher = fisher / (fisher.max() + 1e-12)

        OBJ_WEIGHTS = {
            "balanced":    {"bliss": .30, "grad": .30, "std": .25,
                            "kill": .10, "fisher": .05},
            "synergy":     {"bliss": .50, "grad": .20, "std": .15,
                            "kill": .10, "fisher": .05},
            "surface":     {"bliss": .10, "grad": .40, "std": .30,
                            "kill": .05, "fisher": .15},
            "uncertainty": {"bliss": .05, "grad": .15, "std": .60,
                            "kill": .05, "fisher": .15},
            "maxkill":     {"bliss": .15, "grad": .10, "std": .10,
                            "kill": .55, "fisher": .10},
            "doptimal":    {"bliss": .05, "grad": .20, "std": .15,
                            "kill": .05, "fisher": .55},
        }
        if custom_weights is not None:
            OBJ_WEIGHTS["custom"] = {k: float(custom_weights.get(k, 0.0))
                                     for k in ("bliss", "grad", "std", "kill", "fisher")}
        feature_maps = {
            "bliss": bliss_fine, "grad": grad_mag, "std": std_norm,
            "kill": kill_score, "fisher": fisher,
        }

        # Shared args for _doe_build_plate
        plate_kw = dict(
            fine1=fine1, fine2=fine2,
            combo_fine=combo_fine, std_fine=std_fine,
            bliss_fine=bliss_fine, hsa_fine=hsa_fine,
            mono1_fine=mono1_fine, mono2_fine=mono2_fine,
            cache=cache, d1_smi=d1_smi[1], d2_smi=d2_smi[1],
            cl_feat=cl_feat, norm_conc=norm_conc,
            n_ctrl_row=n_ctrl_row, n_ctrl_col=n_ctrl_col,
            n_blank=n_blank, rows=rows, cols=cols,
            total_wells=total_wells, tolerance=tolerance,
            combo_rows=combo_rows, combo_cols=combo_cols,
        )

        # ---- Build designs: algorithm × objective ----
        # Space-filling algorithms (lhs, uniform, sobol) ignore objectives,
        # so only generate one design per such algorithm.
        SPACE_FILLING_ALGS = {"lhs", "uniform", "sobol"}
        designs = {}
        for alg in algorithms:
            if alg in SPACE_FILLING_ALGS:
                # Only one design — use first objective as placeholder label
                obj = objectives[0]
                key = f"{alg}__{obj}"
                sel_rows, sel_cols = (
                    _alg_lhs(fine1, fine2, combo_rows, combo_cols)
                    if alg == "lhs" else
                    _alg_uniform(fine1, fine2, combo_rows, combo_cols)
                    if alg == "uniform" else
                    _alg_sobol(fine1, fine2, combo_rows, combo_cols)
                )
                design = _doe_build_plate(
                    sel_rows, sel_cols,
                    objective_name=obj, algorithm_name=alg,
                    **plate_kw)
                designs[key] = design
            else:
                for obj in objectives:
                    key = f"{alg}__{obj}"
                    weights = OBJ_WEIGHTS[obj]
                    score = sum(weights[k] * feature_maps[k]
                                for k in weights)

                    if alg == "model_guided":
                        sel_rows, sel_cols = _alg_model_guided(
                            score, fine1, fine2,
                            combo_rows, combo_cols)
                    elif alg == "bayesian":
                        sel_rows, sel_cols = _alg_bayesian(
                            score, std_fine, combo_fine,
                            fine1, fine2,
                            combo_rows, combo_cols)
                    elif alg == "bayesian_coverage":
                        sel_rows, sel_cols = _alg_bayesian_coverage(
                            score, std_fine, fine1, fine2,
                            combo_rows, combo_cols)
                    elif alg == "info_theoretic":
                        sel_rows, sel_cols = _alg_info_theoretic(
                            std_fine, fine1, fine2,
                            combo_rows, combo_cols)
                    elif alg == "imse_gp":
                        sel_rows, sel_cols = _alg_imse_gp(
                            combo_fine, fine1, fine2,
                            combo_rows, combo_cols)
                    elif alg == "minimax":
                        sel_rows, sel_cols = _alg_minimax(
                            combo_fine, std_fine, fine1, fine2,
                            combo_rows, combo_cols)
                    else:
                        sel_rows, sel_cols = _alg_model_guided(
                            score, fine1, fine2,
                            combo_rows, combo_cols)

                    design = _doe_build_plate(
                        sel_rows, sel_cols,
                        objective_name=obj, algorithm_name=alg,
                        **plate_kw)
                    designs[key] = design

        # ---- Comparison table ----
        comparison = None
        design_keys = list(designs.keys())
        if len(design_keys) > 1:
            metric_keys = [
                "meanViability", "minViability",
                "meanBliss", "maxBliss",
                "meanHSA", "maxHSA",
                "meanStd", "maxStd",
                "synergisticWells", "surfaceCoverage",
                "doseSpread1", "doseSpread2",
            ]
            comparison = {
                "metricNames": metric_keys,
                "metricLabels": {
                    "meanViability":  "Mean Viability",
                    "minViability":   "Min Viability",
                    "meanBliss":      "Mean Bliss Excess",
                    "maxBliss":       "Max Bliss Excess",
                    "meanHSA":        "Mean HSA Excess",
                    "maxHSA":         "Max HSA Excess",
                    "meanStd":        "Mean Uncertainty",
                    "maxStd":         "Max Uncertainty",
                    "synergisticWells": "Synergistic Wells",
                    "surfaceCoverage":  "Surface Coverage (std)",
                    "doseSpread1":   "D1 Dose Spread (log)",
                    "doseSpread2":   "D2 Dose Spread (log)",
                },
                "betterDirection": {
                    "meanViability": "lower", "minViability": "lower",
                    "meanBliss": "higher", "maxBliss": "higher",
                    "meanHSA": "higher", "maxHSA": "higher",
                    "meanStd": "lower", "maxStd": "lower",
                    "synergisticWells": "higher",
                    "surfaceCoverage": "higher",
                    "doseSpread1": "higher", "doseSpread2": "higher",
                },
                "designKeys": design_keys,
                "designs": {
                    k: designs[k]["metrics"] for k in design_keys
                },
            }

        row_labels = [chr(65 + i) for i in range(rows)]
        col_labels = [str(j + 1) for j in range(cols)]

        # Downsample the fine grid surface to ~30×30 for visualization
        SURF_N = min(30, N_FINE)
        s_idx1 = np.round(np.linspace(0, N_FINE - 1, SURF_N)).astype(int)
        s_idx2 = np.round(np.linspace(0, N_FINE - 1, SURF_N)).astype(int)
        surf_combo = combo_fine[np.ix_(s_idx1, s_idx2)]
        surf_bliss = bliss_fine[np.ix_(s_idx1, s_idx2)]
        surface = {
            "concs1":  (fine1[s_idx1] * 1e6).tolist(),
            "concs2":  (fine2[s_idx2] * 1e6).tolist(),
            "viability": [[round(v, 4) for v in row]
                          for row in surf_combo.tolist()],
            "bliss":     [[round(v, 4) for v in row]
                          for row in surf_bliss.tolist()],
        }

        # Per-design: indices into the surface for overlay markers
        for key in designs:
            d = designs[key]
            d["selectedConcs1_uM"] = d["d1Concs_uM"]
            d["selectedConcs2_uM"] = d["d2Concs_uM"]

        return jsonify({
            "designs":     designs,
            "designKeys":  design_keys,
            "comparison":  comparison,
            "objectives":  objectives,
            "algorithms":  algorithms,
            "algorithmLabels": {a: DOE_ALGORITHMS[a]["label"]
                                for a in algorithms},
            "rows":        rows,
            "cols":        cols,
            "rowLabels":   row_labels,
            "colLabels":   col_labels,
            "drug1":       drug1_name,
            "drug2":       drug2_name,
            "cellLine":    cell_line,
            "doseSpacing": spacing,
            "numFolds":    cache.get("num_folds", 1),
            "surface":     surface,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ===================================================================
# Single-prediction endpoint for MorganMTL / BERTaSyn / BERTaSyn-A
# ===================================================================

@app.route("/api/predict_single", methods=["POST"])
def api_predict_single():
    """
    Single prediction for v1/v2/v3 models (no concentration input).

    JSON body:
    {
        "drug1": "oxaliplatin",
        "drug2": "cisplatin",
        "cellLine": "A549",
        "modelVersion": 2
    }
    """
    try:
        data       = request.get_json(force=True)
        drug1_name = data.get("drug1", "").replace("_", " ")
        drug2_name = data.get("drug2", "").replace("_", " ")
        cell_line  = data.get("cellLine", "")
        model_ver  = int(data.get("modelVersion", 2))

        if not drug1_name or not cell_line:
            return jsonify({"error": "drug1 and cellLine are required"}), 400

        d1_smiles = get_smiles(drug1_name, {})
        d2_smiles = get_smiles(drug2_name, {}) if drug2_name else None

        if d1_smiles is None:
            return jsonify({"error": f"SMILES not found for {drug1_name}"}), 400
        if drug2_name and d2_smiles is None:
            return jsonify({"error": f"SMILES not found for {drug2_name}"}), 400

        cl_feat = prepareCellLine(cell_line)
        result  = {
            "drug1": drug1_name, "drug2": drug2_name or "(mono)",
            "cellLine": cell_line, "modelVersion": model_ver,
        }

        if model_ver == 1:
            cache  = _load_v1_models()
            d1_t   = torch.tensor(prepareDrug(d1_smiles), dtype=torch.float32, device=device)
            d2_t   = torch.tensor(prepareDrug(d2_smiles if d2_smiles else d1_smiles),
                                  dtype=torch.float32, device=device)
            cl_t   = torch.tensor(cl_feat, dtype=torch.float32, device=device)
            drugAE = cache["drugAE"]; cellAE = cache["cellAE"]; mtl = cache["mtl"]

            with torch.no_grad():
                d1e = drugAE.encoder(d1_t)
                d2e = drugAE.encoder(d2_t)
                cle = cellAE.encoder(cl_t)
                syn, d1_sen, _, _ = mtl(d1e.unsqueeze(0), d2e.unsqueeze(0), cle.unsqueeze(0))
                if d2_smiles:
                    syn2, d2_sen, _, _ = mtl(d2e.unsqueeze(0), d1e.unsqueeze(0), cle.unsqueeze(0))
                    syn = (syn + syn2) / 2

            result["synergyLoewe"]     = round(float(syn.squeeze().item()), 4)
            result["drug1Sensitivity"] = round(float(d1_sen.squeeze().item()), 4)
            if d2_smiles:
                result["drug2Sensitivity"] = round(float(d2_sen.squeeze().item()), 4)

        elif model_ver == 2:
            # v2 returns only 4 values (Loewe + RI, no Bliss/ZIP/HSA/IC50)
            r = run_v2(drug1_name, cell_line, drug2=drug2_name if drug2_name else None)
            result.update(r)

        elif model_ver == 3:
            # v3 returns full multi-output scores
            r = run_v3(drug1_name, cell_line, drug2=drug2_name if drug2_name else None)
            result.update(r)
        else:
            return jsonify({"error": "Use /api/matrix for model v4"}), 400

        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({"error": f"Model weights not found: {e}. Check config.yaml paths for v{model_ver}."}), 404
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/available_models", methods=["GET"])
def api_available_models():
    available = []

    v1_drug = CONFIG["drugAE_path"] + str(DrugAE_OutputDim) + ".pth"
    v1_cell = CONFIG["cellAE_path"] + str(CellAE_OutputDim) + ".pth"
    v1_ok   = (os.path.exists(os.path.join(PROJECT_ROOT, v1_drug)) and
               os.path.exists(os.path.join(PROJECT_ROOT, v1_cell)))
    available.append({
        "version": 1, "label": "MorganMTL", "available": v1_ok,
        "desc": "Morgan fingerprints + descriptors via autoencoders. Outputs: Loewe synergy, drug sensitivity.",
        "hasConcentration": False,
    })

    v2_cell = CONFIG["cellAE_path"] + str(CellAE_OutputDim) + ".pth"
    v2_ok   = os.path.exists(os.path.join(PROJECT_ROOT, v2_cell))
    available.append({
        "version": 2, "label": "BERTaSyn", "available": v2_ok,
        "desc": "ChemBERTa drug embeddings. Outputs: Loewe, Bliss, HSA, ZIP, RI, IC50.",
        "hasConcentration": False,
    })

    v3_cell = CONFIG["cellAE_path"] + str(Ver3_CellAE_OutputDim) + ".pth"
    v3_ok   = os.path.exists(os.path.join(PROJECT_ROOT, v3_cell))
    available.append({
        "version": 3, "label": "BERTaSyn-A", "available": v3_ok,
        "desc": "ChemBERTa + O'Neil/ALMANAC. Outputs: Loewe, Bliss, HSA, ZIP, RI, IC50.",
        "hasConcentration": False,
    })

    v4_ok = (
        os.path.exists(os.path.join(PROJECT_ROOT, CONFIG.get("model_path", ""))) and
        os.path.exists(os.path.join(PROJECT_ROOT, CONFIG.get("chemberta_v4_path", ""))) and
        os.path.exists(os.path.join(PROJECT_ROOT, CONFIG.get("cellAE_v4_path", "")))
    )
    available.append({
        "version": 4, "label": "v4 - Concentration-Aware Viability", "available": v4_ok,
        "desc": "ChemBERTa + concentration inputs. Outputs: monotherapy and combination viability at specified doses.",
        "hasConcentration": True,
    })

    return jsonify(available)


# ===================================================================
# Main
# ===================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CombPredict API Server")
    parser.add_argument("--port",  type=int, default=5000)
    parser.add_argument("--host",  type=str, default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"Starting CombPredict API on {args.host}:{args.port}")
    print(f"Device: {device}")
    print(f"Config: {json.dumps(CONFIG, indent=2)}")
    app.run(host=args.host, port=args.port, debug=args.debug)
