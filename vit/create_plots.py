from glob import glob
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import textwrap
import fire

os.environ["OMP_NUM_THREADS"] = "1"



# if __name__ == "__main__":
#     fire.Fire(main)
def create_all_component_plots(file_path):
    """
    Create plots for all numeric components in metrics.csv vs epoch.
    Combines train + validation curves in one graph if both exist.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    # Load CSV
    data = pd.read_csv(file_path, sep=",")

    if "epoch" not in data.columns or "step" not in data.columns:
        print(f"Skipping {file_path}: missing epoch or step column")
        return

    # Determine steps_per_epoch dynamically
    if len(data["epoch"].dropna()) > 1:
        steps_per_epoch = (data["step"].iloc[-1] + 1) / (data["epoch"].iloc[-1] + 1)
    else:
        steps_per_epoch = 391  # fallback for CIFAR-10 (50k/128 ≈ 391)

    # Define pairs of (train_col, val_col, nice_label)
    column_pairs = [
        ("acc", "val_acc", "Accuracy"),
        ("loss", "val_loss", "Loss"),
        ("reg loss", None, "Reg Loss"),
        # ("inf_value", None, "Inf Value"),
        # ("l2(P)", None, "l2(P)"),
        # ("l2(R)", None, "l2(R)"),
        # ("l2(X_T_X)", None, "l2(X_T_X)"),
        # ("l2(lambda)", None, "l2(lambda)"),
        # ("l2(r_lambda)", None, "l2(r_lambda)"),
        # ("l2(wq_T_wk)", None, "l2(wq_T_wk)"),
        # ("l2(wq_T_wk_X_T)", None, "l2(wq_T_wk_X_T)"),
        # ("lr", None, "Learning Rate"),
        # ("q_kT", None, "q_kT"),
        # ("acc", "val_acc", "Accuracy"),
        # ("loss", "val_loss", "Loss"),
        # ("reg loss", None, "Reg Loss"),
        # ("inf_value", None, "Inf Value"),
        # ("l2(P)", None, "l2(P)"),
        # ("l2(R)", None, "l2(R)"),
        # ("l2(X_T_X)", None, "l2(X_T_X)"),
        # ("l2(lambda)", None, "l2(lambda)"),
        # ("l2(r_lambda)", None, "l2(r_lambda)"),
        # ("l2(wq_T_wk)", None, "l2(wq_T_wk)"),
        # ("l2(wq_T_wk_X_T)", None, "l2(wq_T_wk_X_T)"),
        # ("lr", None, "Learning Rate"),
        # ("q_kT", None, "q_kT"),
        # ("gamma_ln1_layer1", None, "γ LN1 Layer1"),
        # ("beta_ln1_layer1", None, "β LN1 Layer1"),
        # ("gamma_ln2_layer1", None, "γ LN2 Layer1"),
        # ("beta_ln2_layer1", None, "β LN2 Layer1"),

        # ("gamma_ln1_l2_dr_mean", None, "γ LN1 L2 DR"),
        # ("beta_ln1_l2_dr_mean", None, "β LN1 L2 DR"),
        # ("gamma_ln2_l2_dr_mean", None, "γ LN2 L2 DR"),
        # ("beta_ln2_l2_dr_mean", None, "β LN2 L2 DR"),

        # ("gamma_ln1_l2_all_mean", None, "γ LN1 L2 All"),
        # ("beta_ln1_l2_all_mean", None, "β LN1 L2 All"),
        # ("gamma_ln2_l2_all_mean", None, "γ LN2 L2 All"),
        # ("beta_ln2_l2_all_mean", None, "β LN2 L2 All"),
    ]

    for train_col, val_col, label in column_pairs:
        if train_col not in data.columns and (
            val_col is None or val_col not in data.columns
        ):
            print(f"Skipping {label} plot for {file_path}: missing columns")
            continue

        plt.figure(figsize=(10, 8))

        # Train curve
        if train_col in data.columns and not data[train_col].isnull().all():
            plt.plot(
                data["step"] / steps_per_epoch,
                data[train_col],
                label=f"Train {label}",
                color="orange",
            )

        # Validation curve
        if val_col and val_col in data.columns and not data[val_col].isnull().all():
            val_data = data[["epoch", val_col]].dropna()
            plt.plot(
                val_data["epoch"] + 1,
                val_data[val_col],
                label=f"Val {label}",
                color="blue",
                marker="o",
                linestyle="-",
            )

        plt.title(f"{label} vs Epoch")
        plt.xlabel("Epoch")
        plt.ylabel(label)
        if label.lower() == "accuracy":
            plt.ylim(0, 1)
        plt.legend()
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()

        # Save figure next to metrics.csv
        output_path = file_path.replace("metrics.csv", f"{label.replace(' ', '_')}.png")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Created plot for {label} → {output_path}")


if __name__ == "__main__":
    create_all_component_plots(
        r"logs/layers_7/batch_size_128/uniform_init/Ln_Affine_true/grad_clip_inf/newest_revision/c100/vit_c100_200_LN_0_avg0.4_std0.2_dr_Q-drop_none_mlp_0_aa_ls_dr_ratio_0.3_lambda_dr_0.01_grad_inf_0_1_2_3_4_5_6/version_0/metrics.csv"
    )
