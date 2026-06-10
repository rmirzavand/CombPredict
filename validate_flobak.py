"""
Validate CombPredict against the Flobak et al. 2019 secondary screen dataset.
6 drug combinations x 8 cell lines x 5x5 dose matrices x 3 replicates.
"""
import numpy as np
import pandas as pd
import requests
import json
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

API = "http://localhost:8080"
DATA = "c:/CombPredictGUI/data/Data/Secondary screen/NTNU_HTS_secondary_viability_Biological_Average.tsv"

# Drug abbreviation to full name mapping (from Flobak paper)
DRUG_NAMES = {
    "PI": "PI-103",
    "BI": "Doramapimod",
    "D1": "BI-D1870",
    "JN": "JNK-IN-8",
    "G2": "GSK2334470",
    "PD": "PD-0325901",
    "5Z": "5Z-7-Oxozeaenol",
}

CONCS_UM = [0.02, 0.08, 0.4, 2.0, 10.0]  # uM
CELL_LINES = ["A498", "AGS", "COLO 205", "DU-145", "MDA-MB-468", "SF-295", "SW-620", "UACC-62"]

# 6 combinations (PI is always Drug_A in secondary screen)
COMBOS = [
    ("PI", "BI"), ("PI", "D1"), ("PI", "JN"),
    ("PI", "G2"), ("PI", "PD"), ("PI", "5Z"),
]


def load_flobak_data():
    """Load and reshape Flobak secondary screen into 5x5 matrices."""
    df = pd.read_csv(DATA, sep="\t")
    # Filter to combination data (both drugs present)
    combo_df = df[df["Drug._B"].notna()].copy()
    combo_df["Conc_A"] = combo_df["Conc_A"].astype(float)
    combo_df["Conc_B"] = combo_df["Conc_B"].astype(float)

    results = {}
    for cl in CELL_LINES:
        for d1_abbr, d2_abbr in COMBOS:
            cl_df = combo_df[combo_df["Cell.line"] == cl]
            pair_df = cl_df[
                (cl_df["Drug._A"] == d1_abbr) & (cl_df["Drug._B"] == d2_abbr)
            ]
            if len(pair_df) == 0:
                # Try reversed
                pair_df = cl_df[
                    (cl_df["Drug._A"] == d2_abbr) & (cl_df["Drug._B"] == d1_abbr)
                ]
                if len(pair_df) == 0:
                    continue

            # Build 5x5 matrix
            matrix = np.full((5, 5), np.nan)
            for _, row in pair_df.iterrows():
                ca, cb = row["Conc_A"], row["Conc_B"]
                if ca in CONCS_UM and cb in CONCS_UM:
                    i = CONCS_UM.index(ca)
                    j = CONCS_UM.index(cb)
                    matrix[i, j] = row["Average"]

            if not np.all(np.isnan(matrix)):
                key = (cl, d1_abbr, d2_abbr)
                results[key] = matrix  # fractional viability (0-1)

    return results


def predict_matrix(drug1_name, drug2_name, cell_line, concs_uM):
    """Call CombPredict API to get viability predictions."""
    concs_M = [c * 1e-6 for c in concs_uM]
    try:
        resp = requests.post(f"{API}/api/matrix", json={
            "drug1": drug1_name, "drug2": drug2_name,
            "cellLine": cell_line,
            "concs1": concs_M, "concs2": concs_M,
        }, timeout=120)
        data = resp.json()
        if "error" in data:
            return None, data["error"]
        return np.array(data["matrix"]), None
    except Exception as e:
        return None, str(e)


def compute_metrics(pred, exp):
    """Compute PCC, Spearman, RMSE between two matrices."""
    mask = ~(np.isnan(pred.flatten()) | np.isnan(exp.flatten()))
    p = pred.flatten()[mask]
    e = exp.flatten()[mask]
    if len(p) < 3:
        return None
    return {
        "pcc": float(np.corrcoef(p, e)[0, 1]),
        "spearman": float(stats.spearmanr(p, e).correlation),
        "rmse": float(np.sqrt(np.mean((p - e)**2))),
        "mae": float(np.mean(np.abs(p - e))),
        "n": len(p),
    }


# ============================================================
# Main
# ============================================================
print("Loading Flobak secondary screen data...")
flobak = load_flobak_data()
print(f"Loaded {len(flobak)} combination matrices\n")

all_metrics = []
errors = []

for (cl, d1_abbr, d2_abbr), exp_matrix in sorted(flobak.items()):
    d1_name = DRUG_NAMES[d1_abbr]
    d2_name = DRUG_NAMES[d2_abbr]

    pred_matrix, err = predict_matrix(d1_name, d2_name, cl, CONCS_UM)
    if err:
        errors.append((cl, d1_abbr, d2_abbr, err))
        continue

    # exp_matrix is fractional (0-1), pred_matrix is also fractional
    m = compute_metrics(pred_matrix, exp_matrix)
    if m is None:
        continue

    all_metrics.append({
        "cell_line": cl,
        "drug1": d1_abbr,
        "drug2": d2_abbr,
        "drug1_name": d1_name,
        "drug2_name": d2_name,
        **m,
    })

    pcc_str = f"{m['pcc']:.3f}" if not np.isnan(m['pcc']) else "NaN"
    print(f"  {cl:15s} {d1_abbr}-{d2_abbr:3s}  PCC={pcc_str}  rho={m['spearman']:.3f}  "
          f"RMSE={m['rmse']*100:.1f}%  n={m['n']}")


# ============================================================
# Summary
# ============================================================
print(f"\n{'='*60}")
print(f"SUMMARY: {len(all_metrics)} successful, {len(errors)} errors")
print(f"{'='*60}")

if errors:
    print(f"\nErrors ({len(errors)}):")
    for cl, d1, d2, err in errors[:5]:
        print(f"  {cl} {d1}-{d2}: {err[:80]}")

if all_metrics:
    pccs = [m["pcc"] for m in all_metrics if not np.isnan(m["pcc"])]
    spearmans = [m["spearman"] for m in all_metrics if not np.isnan(m["spearman"])]
    rmses = [m["rmse"]*100 for m in all_metrics]

    print(f"\nAcross {len(pccs)} valid combinations:")
    print(f"  PCC:     mean={np.mean(pccs):.3f}  median={np.median(pccs):.3f}  "
          f"range=[{np.min(pccs):.3f}, {np.max(pccs):.3f}]")
    print(f"  Spearman: mean={np.mean(spearmans):.3f}  median={np.median(spearmans):.3f}")
    print(f"  RMSE:    mean={np.mean(rmses):.1f}%  median={np.median(rmses):.1f}%")

    # Per cell line
    print("\nPer cell line:")
    for cl in CELL_LINES:
        cl_metrics = [m for m in all_metrics if m["cell_line"] == cl and not np.isnan(m["pcc"])]
        if cl_metrics:
            cl_pccs = [m["pcc"] for m in cl_metrics]
            print(f"  {cl:15s}  n={len(cl_metrics)}  mean PCC={np.mean(cl_pccs):.3f}  "
                  f"range=[{np.min(cl_pccs):.3f}, {np.max(cl_pccs):.3f}]")

    # Per drug combination
    print("\nPer drug combination:")
    for d1, d2 in COMBOS:
        combo_metrics = [m for m in all_metrics
                         if m["drug1"] == d1 and m["drug2"] == d2 and not np.isnan(m["pcc"])]
        if combo_metrics:
            combo_pccs = [m["pcc"] for m in combo_metrics]
            print(f"  {d1}-{d2:3s}  n={len(combo_metrics)}  mean PCC={np.mean(combo_pccs):.3f}  "
                  f"range=[{np.min(combo_pccs):.3f}, {np.max(combo_pccs):.3f}]")

    # LaTeX table
    print("\n% LATEX TABLE: Flobak validation")
    print("% Cell Line & PI-BI & PI-D1 & PI-JN & PI-G2 & PI-PD & PI-5Z \\\\")
    for cl in CELL_LINES:
        row = f"% {cl:15s}"
        for d1, d2 in COMBOS:
            m = [x for x in all_metrics if x["cell_line"]==cl and x["drug1"]==d1 and x["drug2"]==d2]
            if m and not np.isnan(m[0]["pcc"]):
                row += f" & {m[0]['pcc']:.2f}"
            else:
                row += " & ---"
        row += " \\\\"
        print(row)

print("\nDone!")
