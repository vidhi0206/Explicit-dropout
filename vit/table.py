import os
import re
import pandas as pd
import numpy as np
from create_plots import create_all_component_plots

root_dir = "logs"
results = []

for dirpath, _, filenames in os.walk(root_dir):

    if re.search(r"/c10(/|$)", dirpath):

        if "metrics.csv" not in filenames:
            continue

        file_path = os.path.join(dirpath, "metrics.csv")

        try:

            parent = os.path.dirname(file_path)
            version_folders = [f for f in os.listdir(parent) if f.startswith("version_")]

            if version_folders:
                version_nums = [
                    int(v.split("_")[1]) for v in version_folders
                    if v.split("_")[1].isdigit()
                ]

                latest_version = max(version_nums)
                latest_folder = f"version_{latest_version}"

                if latest_folder not in file_path:
                    continue

            # ------------------------
            # Extract metadata
            # ------------------------

            dataset_match = re.search(r"vit_(c(?:10|100))_(\d+)", file_path)
            seed_match = re.search(r"seed_(\d+)", file_path)

            dr_mha_match = re.search(r"dr_(Q|K|V|AV|none|capq|capk|capv)", file_path)
            drop_mha_match = re.search(r"(drop_attn|dropkey|drop_none|drop_kq|drop_k|drop_q|drop_v|drop_out)", file_path)
            mlp_match = re.search(r"_mlp_([^_\\/]+)", file_path)

            lambda_match = re.search(r"lambda_dr_([0-9]*\.?[0-9]+)", file_path)
            lr_match = re.search(r"lr_([0-9]*\.?[0-9]+)", file_path)

            dataset = dataset_match.group(1) if dataset_match else None
            seed = seed_match.group(1) if seed_match else None

            dr_mha = dr_mha_match.group(1) if dr_mha_match else None
            drop_mha = drop_mha_match.group(1) if drop_mha_match else None

            dr_mlp_mode = mlp_match.group(1) if mlp_match else None

            lambda_dr = float(lambda_match.group(1)) if lambda_match else None
            lr = float(lr_match.group(1)) if lr_match else None

            # ------------------------
            # Load CSV
            # ------------------------

            df = pd.read_csv(file_path)

            acc = df["acc"].dropna().iloc[-1] if "acc" in df.columns and df["acc"].notna().any() else None
            val_acc = df["val_acc"].dropna().iloc[-1] if "val_acc" in df.columns and df["val_acc"].notna().any() else None
            test_acc = df["test_acc"].dropna().iloc[-1] if "test_acc" in df.columns and df["test_acc"].notna().any() else None

            # convert to percentage
            acc = acc * 100 if acc is not None else None
            val_acc = val_acc * 100 if val_acc is not None else None
            test_acc = test_acc * 100 if test_acc is not None else None

            # ------------------------
            # MLP mode mapping
            # ------------------------

            dr_mlp_name_map = {
                0: "orig",
                1: "none",
                2: "reg",
                3: "paper"
            }

            try:
                dr_mlp_mode = int(dr_mlp_mode)
                dr_mlp_name = dr_mlp_name_map.get(dr_mlp_mode, "unknown")
            except:
                dr_mlp_name = None

            # ------------------------
            # Store result
            # ------------------------

            results.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "dr_mha": dr_mha,
                    "drop_mha": drop_mha,
                    "dr_mlp": dr_mlp_name,
                    "lr": lr,
                    "lambda_dr": lambda_dr,
                    "acc": acc,
                    "val_acc": val_acc,
                    "test_acc": test_acc,
                }
            )

        except Exception as e:
            print(f"Skipping {file_path}: {e}")


# ------------------------
# Create dataframe
# ------------------------

df_results = pd.DataFrame(results)

df_results = df_results.sort_values(by="val_acc", ascending=False)


# ------------------------
# Format numbers for LaTeX
# ------------------------

def format_small(x):
    if pd.isna(x):
        return "-"
    return f"{x:.4f}".rstrip("0").rstrip(".")


df_results["lr"] = df_results["lr"].apply(format_small)
df_results["lambda_dr"] = df_results["lambda_dr"].apply(format_small)


# ------------------------
# TABLE 1: RAW RESULTS
# ------------------------

latex_table = df_results.to_latex(
    index=False,
    float_format="{:.2f}".format
)

latex_table = (
    latex_table.replace("NaN", "-")
    .replace("_", "\\_")
    .replace("tabular", "longtable")
)

with open("results_table.tex", "w") as f:
    f.write(latex_table)

print("Saved results_table.tex")


# ------------------------
# TABLE 2: MEAN ± STD
# ------------------------

df_group = df_results.copy()

df_group["lr"] = pd.to_numeric(df_group["lr"], errors="coerce") 
df_group["lambda_dr"] = pd.to_numeric(df_group["lambda_dr"], errors="coerce")

summary = (
    df_group
    .groupby(["dr_mha", "drop_mha", "dr_mlp", "lambda_dr", "lr"],dropna=False)
    .agg(
        val_mean=("val_acc", "mean"),
        val_std=("val_acc", "std"),
        test_mean=("test_acc", "mean"),
        test_std=("test_acc", "std"),
        seeds=("seed", "count")
    )
    .reset_index()
)



summary["val_acc"] = summary.apply(
    lambda r: f"{r.val_mean:.2f} $\\pm$ {r.val_std:.2f}" if not pd.isna(r.val_std) else f"{r.val_mean:.2f}",
    axis=1
)

summary["test_acc"] = summary.apply(
    lambda r: f"{r.test_mean:.2f} $\\pm$ {r.test_std:.2f}" if not pd.isna(r.test_std) else f"{r.test_mean:.2f}",
    axis=1
)


summary["lambda_dr"] = summary["lambda_dr"].apply(format_small)
summary["lr"] = summary["lr"].apply(format_small)


summary_table = summary[
    ["dr_mha", "drop_mha", "dr_mlp", "lambda_dr", "lr", "seeds", "val_acc", "test_acc"]
]


latex_summary = summary_table.to_latex(index=False)

latex_summary = (
    latex_summary.replace("_", "\\_")
    .replace("tabular", "longtable")
)

with open("results_summary.tex", "w") as f:
    f.write(latex_summary)

print("Saved results_summary.tex")