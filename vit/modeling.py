from fire import Fire
import multiprocessing
from multiprocessing import Pool, set_start_method
import itertools
from main import main
import main
import sys

# Parameters
lambdas = [0.001,0.005,0.0001,0.0005]
batch_sizes = [128]
num_layers_list = [7]
lr = [0.001,0.005,0.0001,0.0005]
datasets = ["c10"]
dr_mha_list = ["AV"]
dr_mlp_modes = [2]
drop_mha_list = ["drop_none"]
drop_ratios = [0.2]
seed = [42,43,44,45, 46]

# CLI args
gpu = sys.argv[1]       # e.g. "0"
grad_clip = float(sys.argv[2]) if sys.argv[2] != "inf" else float("inf")

# Device string for main()
device = f"cuda:{gpu}"

# Loop through all configurations
for s in seed:
    for lr_val in lr:
        for drop in drop_mha_list:
            for drt in dr_mha_list:
                for bs in batch_sizes:
                    for nl in num_layers_list:
                        for ds in datasets:
                            for p in drop_ratios:
                                for lam in lambdas:
                                    for mlp in dr_mlp_modes:
                                        # Decide dr_layers based on dr_mha type
                                        if drt in ["Q", "K", "V", "capq", "capk", "capv"]:
                                            dr_layer_str="0,1,2,3,4,5,6"
                                            # for i in range(nl):
                                            #     dr_layers_str = ",".join(str(dl) for dl in range(i + 1))
                                            print(f"Running on GPU {gpu}: dataset={ds}, batch_size={bs}, Lambda_dropout={lam}, drop_mha={drop}, dr_mha={drt}, dr_mlp_mode={mlp}, dr_layers={dr_layer_str}, dropout={p}, lr= {lr_val}, seed={s}, grad_clip={grad_clip}")

                                            # Call main() directly
                                            main.main(
                                                dataset=ds,
                                                batch_size=bs,
                                                num_layers=nl,
                                                drop_mha=drop,
                                                dr_mha=drt,
                                                dr_mlp_mode=mlp,
                                                dr_layers=dr_layer_str,
                                                Lambda_dropout=lam,
                                                dropout=p,
                                                grad_clip=grad_clip,
                                                max_epochs=200,
                                                device=device,
                                                label_smoothing=True,
                                                autoaugment=True,
                                                lr=lr_val,
                                                seed=s
                                            )
                                        else:
                                            dr_layer_str=""

                                            print(f"Running on GPU {gpu}: dataset={ds}, batch_size={bs}, Lambda_dropout={lam}, drop_mha={drop}, dr_mha={drt}, dr_mlp_mode={mlp}, dr_layers={dr_layer_str}, dropout={p}, lr= {lr_val}, seed={s}, grad_clip={grad_clip}")

                                            # Call main() directly
                                            main.main(
                                                dataset=ds,
                                                batch_size=bs,
                                                num_layers=nl,
                                                drop_mha=drop,
                                                dr_mha=drt,
                                                dr_mlp_mode=mlp,
                                                dr_layers="",
                                                Lambda_dropout=lam,
                                                dropout=p,
                                                grad_clip=grad_clip,
                                                max_epochs=200,
                                                device=device,
                                                label_smoothing=True,
                                                autoaugment=True,
                                                lr=lr_val,
                                                seed=s
                                            )