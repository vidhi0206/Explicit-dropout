import os
import re
import json
import pandas as pd
import numpy as np

# Root logs directory
root_dir = "models"

results = []

for dirpath, _, filenames in os.walk(root_dir):
    if "log_tran&test.txt" not in filenames:
        continue

    file_path = os.path.join(dirpath, "log_tran&test.txt")

    try:
        # -----------------------------
        # Path-based metadata extraction
        # -----------------------------

        # Normalize path for safety
        norm_path = file_path.replace("\\", "/")

        # Core structure
        base_match = re.search(
            r"models/en_(\d+)/([^/]+)/([^/]+)/([^/]+)/([^/]+)/log_tran&test.txt",
            norm_path
        )

        if not base_match:
            raise ValueError("Path format mismatch")

        layers, dataset, lr, seed, exp_name = base_match.groups()

        # -----------------------------
        # Extract from exp_name
        # -----------------------------
        epoch_match = re.search(r"^(\d+)", exp_name)
        dr_mha_match = re.search(r"dr_([A-Za-z]+)-", exp_name)
        drop_mha_match = re.search(r"-([^_]+(?:_[^_]+)*)_mlp_", exp_name)
        mlp_match = re.search(r"mlp_(\d+)", exp_name)
        dr_ratio_match = re.search(r"dr_ratio_([0-9]*\.?[0-9]+)", exp_name)
        lambda_dr_match = re.search(r"lambda_dr_([0-9]*\.?[0-9]+)", exp_name)
        gamma_match = re.search(r"Gamma_([0-9]*\.?[0-9]+)", exp_name)

        epochs = epoch_match.group(1) if epoch_match else None
        dr_mha = dr_mha_match.group(1) if dr_mha_match else None
        drop_mha = drop_mha_match.group(1) if drop_mha_match else None
        dr_mlp = mlp_match.group(1) if mlp_match else None
        dr_ratio = dr_ratio_match.group(1) if dr_ratio_match else None
        lambda_dr = lambda_dr_match.group(1) if lambda_dr_match else None
        gamma = gamma_match.group(1) if gamma_match else None

        # -----------------------------
        # Read JSON-lines log
        # -----------------------------
        with open(file_path, "r") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        if not lines:
            continue

        last = lines[-1]

        results.append({
            "dataset": dataset,
            "layers": layers,
            "lr": lr,
            "seed": seed,
            "epochs": epochs,
            "dr_mha": dr_mha,
            "drop_mha": drop_mha,
            "dr_mlp": dr_mlp,
            "dr_ratio": dr_ratio,
            "lambda_dr": lambda_dr,
            "gamma": gamma,
            "train_loss": last.get("train_loss"),
            "test_loss": last.get("test_loss"),
            "test_map": last.get("test_map"),
        })

    except Exception as e:
        print(f"Skipping {file_path}: {e}")

# -----------------------------
# Sort by best MAP
# -----------------------------
results.sort(
    key=lambda x: (
        -1 if x["test_map"] is None or np.isnan(x["test_map"]) else x["test_map"]
    ),
    reverse=True,
)

df_results = pd.DataFrame(results)

# -----------------------------
# LaTeX table
# -----------------------------
latex_table = df_results.to_latex(
    index=False,
    float_format="{:.4f}".format
)

latex_table = (
    latex_table
    .replace("NaN", "-")
    .replace("_", "\\_")
    .replace("tabular", "longtable")
)

with open("results_table.tex", "w") as f:
    f.write(latex_table)

print("LaTeX table saved as results_table.tex")

# ------------------------
# TABLE 2: MEAN ± STD
# ------------------------

df_group = df_results.copy()

# Ensure numeric types
df_group["lr"] = pd.to_numeric(df_group["lr"], errors="coerce")
df_group["lambda_dr"] = pd.to_numeric(df_group["lambda_dr"], errors="coerce")
df_group["test_map"] = pd.to_numeric(df_group["test_map"], errors="coerce")

# Helper for formatting small values
def format_small(x):
    if pd.isna(x):
        return "-"
    if x < 1e-3:
        return f"{x:.1e}"
    return f"{x:.4f}"

# Group and aggregate
summary = (
    df_group
    .groupby(["dataset","dr_mha", "drop_mha", "dr_mlp", "lambda_dr", "lr"], dropna=False)
    .agg(
        test_mean=("test_map", "mean"),
        test_std=("test_map", "std"),
        seeds=("seed", "count")
    )
    .reset_index()
)

# Format mean ± std
summary["test_map"] = summary.apply(
    lambda r: f"{r.test_mean*100:.2f} $\\pm$ {r.test_std*100:.2f}\\%"
    if not pd.isna(r.test_std)
    else f"{r.test_mean*100:.2f}\\%",
    axis=1
)

# Format numeric columns
summary["lambda_dr"] = summary["lambda_dr"].apply(format_small)
summary["lr"] = summary["lr"].apply(format_small)

# Final table
summary_table = summary[
    ["dataset","dr_mha", "drop_mha", "dr_mlp", "lambda_dr", "lr", "seeds", "test_map"]
]

# -----------------------------
# LaTeX export
# -----------------------------
latex_summary = summary_table.to_latex(index=False)

latex_summary = (
    latex_summary
    .replace("NaN", "-")
    .replace("_", "\\_")
    .replace("tabular", "longtable")
)

with open("results_summary.tex", "w") as f:
    f.write(latex_summary)

print("Saved results_summary.tex")