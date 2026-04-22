import os
import re
import pandas as pd

root_dir = "OadTR/audio_classification/raw_results"

results = []

# -----------------------------
# Regex for final metrics
# -----------------------------
LAST_LINE_RE = re.compile(
    r"epoch=(\d+).*?val_acc=([0-9.]+).*?test_acc=([0-9.]+)"
)

# -----------------------------
# Valid drop_mha values
# -----------------------------
DROP_MHA_OPTIONS = {
    "drop_attn",
    "drop_k",
    "drop_q",
    "drop_v",
    "drop_k&q",
    "drop_kq",
    "drop_out",
    "drop_none",
    "dropkey",
}

# -----------------------------
# Walk through logs
# -----------------------------
for dirpath, _, filenames in os.walk(root_dir):
    for fname in filenames:
        if not fname.endswith(".txt"):
            continue

        file_path = os.path.join(dirpath, fname)

        try:
            # -----------------------------
            # Read file
            # -----------------------------
            with open(file_path, "r") as f:
                lines = f.readlines()

            if not lines:
                continue

            # -----------------------------
            # Extract last line metrics
            # -----------------------------
            last_line = lines[-1]
            m = LAST_LINE_RE.search(last_line)
            if not m:
                continue

            final_epoch = int(m.group(1))
            val_acc = float(m.group(2))
            test_acc = float(m.group(3))

            # -----------------------------
            # Extract path metadata
            # -----------------------------
            rel_path = os.path.relpath(file_path, root_dir)
            path_parts = rel_path.split(os.sep)

            # lay_X / seed_Y / Lambda_Z / filename
            layers = int(path_parts[0].split("_")[1])
            seed = int(path_parts[1].split("_")[1])
            lambda_val = float(path_parts[2].split("_")[1])

            # -----------------------------
            # Parse filename
            # -----------------------------
            filename = path_parts[3].replace(".txt", "")
            parts = filename.split("_")

            # Right-side values (always stable)
            dropout = float(parts[-1])
            dr_mlp = int(parts[-2])

            # -----------------------------
            # Detect drop_mha
            # -----------------------------
            drop_mha = None
            split_idx = None

            for i in range(len(parts)):
                # Try 2-token match (drop_none, drop_out)
                if i + 1 < len(parts):
                    candidate = parts[i] + "_" + parts[i + 1]
                    if candidate in DROP_MHA_OPTIONS:
                        drop_mha = candidate
                        split_idx = i
                        break

                # Try 1-token match (dropkey)
                candidate = parts[i]
                if candidate in DROP_MHA_OPTIONS:
                    drop_mha = candidate
                    split_idx = i
                    break

            if drop_mha is None:
                raise ValueError(f"Could not parse drop_mha in {filename}")

            # -----------------------------
            # Remaining fields (correct indexing)
            # -----------------------------
            epochs = int(parts[split_idx - 3])
            lr = float(parts[split_idx - 2])
            dr_mha = parts[split_idx - 1]
            dataset = "_".join(parts[:split_idx - 3])

            # -----------------------------
            # Store result
            # -----------------------------
            results.append({
                "dataset": dataset,
                "layers": layers,
                "epochs": epochs,
                "lr": lr,
                "lambda": lambda_val,
                "dr_mha": dr_mha,
                "drop_mha": drop_mha,
                "dr_mlp": dr_mlp,
                "dropout": dropout,
                "seed": seed,
                "final_epoch": final_epoch,
                "val_acc": val_acc,
                "test_acc": test_acc,
            })

        except Exception as e:
            print(f"Skipping {file_path}: {e}")

# -----------------------------
# Build DataFrame
# -----------------------------
df = pd.DataFrame(results)

if df.empty:
    print("No results found.")
    exit()

# Sort by validation accuracy
df = df.sort_values(by="val_acc", ascending=False)

print(df.head())

# -----------------------------
# Export LaTeX
# -----------------------------
latex_table = df.to_latex(
    index=False,
    float_format="%.6f"
)

latex_table = (
    latex_table
    .replace("NaN", "-")
    .replace("_", "\\_")
    .replace("tabular", "longtable")
)

with open("results_table.tex", "w") as f:
    f.write(latex_table)

print("✅ LaTeX table saved as results_table.tex")

# ------------------------
# TABLE 2: MEAN ± STD
# ------------------------

df_group = df.copy()   # <-- use your parsed dataframe

# Ensure numeric types
df_group["lr"] = pd.to_numeric(df_group["lr"], errors="coerce")
df_group["lambda"] = pd.to_numeric(df_group["lambda"], errors="coerce")
df_group["test_acc"] = pd.to_numeric(df_group["test_acc"], errors="coerce")
df_group["val_acc"] = pd.to_numeric(df_group["val_acc"], errors="coerce")

# ------------------------
# Helper for formatting
# ------------------------
def format_small(x):
    if pd.isna(x):
        return "-"
    if x < 1e-3:
        return f"{x:.1e}"
    return f"{x:.6f}"

# ------------------------
# Group and aggregate
# ------------------------
summary = (
    df_group
    .groupby(
        ["dataset", "dr_mha", "drop_mha", "dr_mlp", "lambda", "lr"],
        dropna=False
    )
    .agg(
        test_mean=("test_acc", "mean"),
        test_std=("test_acc", "std"),
        val_mean=("val_acc", "mean"),
        val_std=("val_acc", "std"),
        seeds=("seed", "count")
    )
    .reset_index()
)

# ------------------------
# Format mean ± std
# ------------------------
summary["test_acc"] = summary.apply(
    lambda r: f"{r.test_mean:.2f} $\\pm$ {r.test_std:.2f}"
    if not pd.isna(r.test_std)
    else f"{r.test_mean:.2f}",
    axis=1
)

summary["val_acc"] = summary.apply(
    lambda r: f"{r.val_mean:.2f} $\\pm$ {r.val_std:.2f}"
    if not pd.isna(r.val_std)
    else f"{r.val_mean:.2f}",
    axis=1
)

# ------------------------
# Format numeric columns
# ------------------------
summary["lambda"] = summary["lambda"].apply(format_small)
summary["lr"] = summary["lr"].apply(format_small)

# ------------------------
# Final table
# ------------------------
summary_table = summary[
    [
        "dataset",
        "dr_mha",
        "drop_mha",
        "dr_mlp",
        "lambda",
        "lr",
        "seeds",
        "val_acc",
        "test_acc",
    ]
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

print("✅ Saved results_summary.tex")