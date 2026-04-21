import argparse
import os
import comet_ml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import random
import torchvision
import pytorch_lightning as pl
import warmup_scheduler
import numpy as np
import csv
from create_plots import create_all_component_plots
import math
from utils import get_model, get_dataset, get_experiment_name, get_criterion
from da import CutMix, MixUp
import fire


def is_experiment_done(experiment_name, logs_dir="logs"):
    """
    Check if the experiment is already completed by looking for its log directory.

    Args:
        experiment_name (str): The name of the experiment.
        logs_dir (str): Path to the logs directory.

    Returns:
        bool: True if the experiment log exists, False otherwise.
    """
    experiment_path = os.path.join(logs_dir, experiment_name)
    print(experiment_path)
    return os.path.exists(experiment_path)

def main(
    api_key=None, #API Key for Comet.ml
    dataset="c10", #c10, c100
    num_classes=10,
    model_name="vit",
    patch=8,
    batch_size=128,
    eval_batch_size=1024,
    lr=1e-3,
    min_lr=1e-4,
    beta1=0.9,
    beta2=0.999,
    off_benchmark=False,
    max_epochs=200,
    dry_run=False,
    weight_decay=5e-5,
    warmup_epoch=5,
    precision=32,
    autoaugment=False,
    criterion="ce",
    label_smoothing=False,
    smoothing=0.1,
    rcpaste=False,
    cutmix=False,
    mixup=False,
    dropout=0.0,
    head=12,
    num_layers=7,
    hidden=384,
    mlp_hidden=384,
    off_cls_token=False,
    seed=42,
    project_name="VisionTransformer",
    dr_layers=[],
    Lambda_dropout=0.01,
    grad_clip=2.0,
    LN_mode=0, # 0=both, 1=ln1, 2=ln2
    ln_mean=0.4,
    ln_std=0.2,
    ln_init="uniform", #auto, uniform, xavier
    drop_mha="drop_none",
    dr_mha="none", #Q,K,V,none,capq,capk,capv(dropout regularizer from paper Dropout: Explicit Forms and Capacity Control)
    dr_mlp_mode=0, # 0= both layers of mlp will use nn.dropout, 1= no layer will use dropout, 2 = both layers will use dr_mlp_dropout 3 = both layers will use cap dropout from paper Dropout: Explicit Forms and Capacity Control
    device="cuda:0"
):
    """    
    for drop mha we have the following options
    drop_attn = drop attention, dropout before multiplying with V but after softmax
    drop_k = dropout on key (dropkey)
    drop_q = dropout on query
    drop_v = dropout on value
    drop_k&q = dropout on key and query
    dropkey = dropout on product of key and query (right before softmax)
    drop_out = standard dropout after multiplying with V
    drop_none = no dropout 
    no dropout will be applied when dropout rate is 0.0 or none of the above options is selected
    """
    if isinstance(dr_layers, tuple):
        dr_layers = list(dr_layers)
    elif isinstance(dr_layers, str):
        dr_layers = [int(x) for x in dr_layers.split(",") if x.strip() != ""]
    elif not isinstance(dr_layers, list):
        dr_layers = [dr_layers]
    print(dr_layers)
    args = locals()

    torch.manual_seed(args["seed"])
    torch.cuda.manual_seed_all(args["seed"])
    np.random.seed(args["seed"])
    random.seed(args["seed"])

    print(args["grad_clip"])
    args["benchmark"] = True if not args["off_benchmark"] else False

    args["num_workers"] = 2 if "cuda" in device else 1
    args["is_cls_token"] = True if not args["off_cls_token"] else False
    if "cuda" not in device:
        args["precision"] = 32

    accelerator = "gpu" if "cuda" in device else "cpu"
    print(accelerator)

    if "cuda" in device:
        devices = [int(device.replace("cuda:", ""))]
    else:
        devices = "auto"

    if args["mlp_hidden"] != args["hidden"] * 4:
        print(
            f"[INFO] In the original paper, mlp_hidden(CURRENT:{args['mlp_hidden']}) is set to: {args['hidden']*4}(={args['hidden']}*4)"
        )

    experiment_name = get_experiment_name(args)
    print(experiment_name)
    if is_experiment_done(
        experiment_name,
        f"logs/lys_{num_layers}/bs_{batch_size}/uniform_init/Ln_Af_true/grad_clip_{grad_clip}/{args['dataset']}/lr_{args['lr']}/seed_{args['seed']}",
    ):
        print(f"[INFO] Experiment {experiment_name} is already done. Exiting.")
        return


    train_ds, test_ds = get_dataset(args)
    # Define validation split size (e.g., 20%)
    val_ratio = 0.2
    val_size = int(len(train_ds) * val_ratio)
    train_size = len(train_ds) - val_size
    generator = torch.Generator().manual_seed(42)

    # Split the dataset
    train_ds, val_ds = random_split(train_ds, [train_size, val_size], generator=generator)

    # Create DataLoaders
    train_dl = DataLoader(
        train_ds,
        batch_size=args["batch_size"],
        shuffle=True,
        num_workers=args["num_workers"],
        pin_memory=True,
        persistent_workers=False,
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=args["eval_batch_size"],
        shuffle=False,
        num_workers=args["num_workers"],
        pin_memory=True,
        persistent_workers=False,
    )

    test_dl = DataLoader(
        test_ds,
        batch_size=args["eval_batch_size"],
        shuffle=False,
        num_workers=args["num_workers"],
        pin_memory=True,
        persistent_workers=False,
    )

    class Net(pl.LightningModule):
        def __init__(self, hparams):
            super(Net, self).__init__()
            # self.hparams = hparams
            self.hparams.update(hparams)
            self.model = get_model(hparams)
            if self.model is None:
                raise ValueError("Model initialization failed!")
            if self.hparams.Lambda_dropout > 0 and self.hparams.ln_init == "uniform":
                self._initialize_layernorm()
            if self.hparams.Lambda_dropout > 0 and self.hparams.ln_init == "xavier":
                self.xavier_init(self.model)
            self.criterion = get_criterion(args)
            self.dropout_regularizer = 0
            if hparams["cutmix"]:
                self.cutmix = CutMix(hparams["size"], beta=1.0)
            if hparams["mixup"]:
                self.mixup = MixUp(alpha=1.0)
            self.log_image_flag = hparams["api_key"] is None
            self.dropout_regularizer = 0
            self.q_kT = 0
            self.reg_loss = 0

        def xavier_init(self, model):
            for module in self.model.modules():
                if isinstance(module, nn.LayerNorm):
                    module.bias.data.fill_(0.5)
                    bound = math.sqrt(6) / math.sqrt(module.weight.shape[0])
                    torch.nn.init.uniform_(module.weight, -bound, bound)
            

        def truncated_normal(self, tensor, mean=0.5, std=0.25, lower=0.0, upper=1.0):
            """
            Initialize a tensor with a truncated normal distribution.
            """
            with torch.no_grad():
                tensor.normal_(mean, std)
                tensor.clamp_(min=lower, max=upper)

        def _initialize_layernorm(self):

            for module in self.model.modules():

                if isinstance(module, nn.LayerNorm):
                    self.truncated_normal(
                        module.weight,
                        mean=self.hparams.ln_mean,
                        std=self.hparams.ln_std,
                    )
                    module.bias.data.fill_(0.5)

        def forward(self, x):
            # print(self.model(x).shape)
            return self.model(x)

        def configure_optimizers(self):
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.hparams.lr,
                betas=(self.hparams.beta1, self.hparams.beta2),
                weight_decay=self.hparams.weight_decay,
            )
            self.base_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.hparams.max_epochs,
                eta_min=self.hparams.min_lr,
            )
            self.scheduler = warmup_scheduler.GradualWarmupScheduler(
                self.optimizer,
                multiplier=1.0,
                total_epoch=self.hparams.warmup_epoch,
                after_scheduler=self.base_scheduler,
            )
            return [self.optimizer], [self.scheduler]

        def training_step(self, batch, batch_idx):
            img, label = batch
            if self.hparams.cutmix or self.hparams.mixup:
                if self.hparams.cutmix:
                    img, label, rand_label, lambda_ = self.cutmix((img, label))
                elif self.hparams.mixup:
                    if np.random.rand() <= 0.8:
                        img, label, rand_label, lambda_ = self.mixup((img, label))
                    else:
                        img, label, rand_label, lambda_ = (
                            img,
                            label,
                            torch.zeros_like(label),
                            1.0,
                        )
                out = self.model(img)
                if self.model.criterion_tr:
                    self.dropout_regularizer = sum(
                        [(r) for r in self.model.criterion_tr]
                    )
                else:
                    self.dropout_regularizer = torch.zeros([])

                if (self.hparams.dropout == 0) or (not self.hparams.dr_layers and not self.hparams.dr_mlp_mode == 2):
                    reg_loss = 0
                else:
                    reg_loss = (
                        (0.5 * self.hparams.Lambda_dropout) / self.hparams.batch_size
                    ) * self.dropout_regularizer
                    reg_loss = reg_loss * (1 / len(self.hparams.dr_layers))
                    
                q_kT = torch.norm(torch.tensor(self.model.batch_qk_weights))
                loss = self.criterion(out, label) * lambda_ + self.criterion(
                    out, rand_label
                ) * (1.0 - lambda_)
                self.reg_loss = reg_loss
                loss += reg_loss
            else:
                out = self(img)
                if self.model.criterion_tr:
                    self.dropout_regularizer = sum(
                        [(r) for r in self.model.criterion_tr]
                    )
                else:
                    self.dropout_regularizer = torch.zeros([])
                if (self.hparams.dropout == 0) or (not self.hparams.dr_layers and not self.hparams.dr_mlp_mode == 2):
                    reg_loss = 0
                else:
                    if self.hparams.dr_mlp_mode == 3 or self.hparams.dr_mha in ["capq", "capk", "capv"]:
                        reg_loss = self.dropout_regularizer
                    else:
                        reg_loss = (
                            (0.5 * self.hparams.Lambda_dropout) / self.hparams.batch_size
                        ) * self.dropout_regularizer
                q_kT = torch.norm(torch.tensor(self.model.batch_qk_weights))
                self.reg_loss = reg_loss
                loss = self.criterion(out, label)
                loss += reg_loss

            if not self.log_image_flag and not self.hparams.dry_run:
                self.log_image_flag = True
                self._log_image(img.clone().detach().cpu())

            acc = torch.eq(out.argmax(-1), label).float().mean()
            self.log("inf_value", self.model.count_infinite_tr)
            # self.log("l2_(1st_norm)", self.model.l2_la1_weights)
            # self.log("l2_(2nd_norm)", self.model.l2_la2_weights)
            self.log("l2(wq_T_wk_X_T)", self.model.l2_wq_T_wk_X_T)
            self.log("l2(wq_T_wk)", self.model.l2_wq_T_wk)
            self.log("l2(P)", self.model.l2_P)
            self.log("l2(X_T_X)", self.model.X_T_X)
            self.log("l2(lambda)", self.model.l2_lambda)
            self.log("l2(R)", self.model.l2_R)
            self.log("l2(r_lambda)", self.model.l2_r_lambda)
            self.log("q_kT", q_kT)
            self.log("reg loss", reg_loss)
            # self.log("gamma_ln1_layer1", self.model.gamma_ln1_layer1)
            # self.log("beta_ln1_layer1", self.model.beta_ln1_layer1)
            # self.log("gamma_ln2_layer1", self.model.gamma_ln2_layer1)
            # self.log("beta_ln2_layer1", self.model.beta_ln2_layer1)
            # # Log LayerNorm L2 norms for DR Transformer layers
            # self.log("gamma_ln1_l2_dr_mean", torch.mean(torch.tensor(self.model.gamma_ln1_l2_dr)))
            # self.log("beta_ln1_l2_dr_mean", torch.mean(torch.tensor(self.model.beta_ln1_l2_dr)))
            # self.log("gamma_ln2_l2_dr_mean", torch.mean(torch.tensor(self.model.gamma_ln2_l2_dr)))
            # self.log("beta_ln2_l2_dr_mean", torch.mean(torch.tensor(self.model.beta_ln2_l2_dr)))

            # # Log LayerNorm L2 norms for all layers
            # self.log("gamma_ln1_l2_all_mean", torch.mean(torch.tensor(self.model.gamma_ln1_l2_all)))
            # self.log("beta_ln1_l2_all_mean", torch.mean(torch.tensor(self.model.beta_ln1_l2_all)))
            # self.log("gamma_ln2_l2_all_mean", torch.mean(torch.tensor(self.model.gamma_ln2_l2_all)))
            # self.log("beta_ln2_l2_all_mean", torch.mean(torch.tensor(self.model.beta_ln2_l2_all)))
            # self.log("L_v", L_v)
            self.log("loss", loss)
            self.log("acc", acc)
            return loss

        def on_train_epoch_end(self):
            self.log(
                "lr",
                self.optimizer.param_groups[0]["lr"],  # , on_epoch=self.current_epoch
            )

        def validation_step(self, batch, batch_idx):
            img, label = batch
            out = self(img)
            loss = self.criterion(out, label)
            acc = torch.eq(out.argmax(-1), label).float().mean()
            self.log("inf_value", self.model.count_infinite_tr)
            # self.log("l2_(1st_norm)", self.model.l2_la1_weights, on_step=True)
            # self.log("l2_(2nd_norm)", self.model.l2_la2_weights, on_step=True)
            self.log("l2(wq_T_wk_X_T)", self.model.l2_wq_T_wk_X_T)
            self.log("l2(wq_T_wk)", self.model.l2_wq_T_wk)
            self.log("l2(P)", self.model.l2_P)
            self.log("l2(X_T_X)", self.model.X_T_X)
            self.log("l2(lambda)", self.model.l2_lambda)
            self.log("l2(R)", self.model.l2_R)
            self.log("l2(r_lambda)", self.model.l2_r_lambda)
            self.log("q_kT", self.q_kT)
            self.log("reg loss", self.reg_loss)
            # self.log("gamma_ln1_layer1", self.model.gamma_ln1_layer1)
            # self.log("beta_ln1_layer1", self.model.beta_ln1_layer1)
            # self.log("gamma_ln2_layer1", self.model.gamma_ln2_layer1)
            # self.log("beta_ln2_layer1", self.model.beta_ln2_layer1)
            # Log LayerNorm L2 norms for DR Transformer layers
            # self.log("gamma_ln1_l2_dr_mean", torch.mean(torch.tensor(self.model.gamma_ln1_l2_dr)))
            # self.log("beta_ln1_l2_dr_mean", torch.mean(torch.tensor(self.model.beta_ln1_l2_dr)))
            # self.log("gamma_ln2_l2_dr_mean", torch.mean(torch.tensor(self.model.gamma_ln2_l2_dr)))
            # self.log("beta_ln2_l2_dr_mean", torch.mean(torch.tensor(self.model.beta_ln2_l2_dr)))

            # Log LayerNorm L2 norms for all layers
            # self.log("gamma_ln1_l2_all_mean", torch.mean(torch.tensor(self.model.gamma_ln1_l2_all)))
            # self.log("beta_ln1_l2_all_mean", torch.mean(torch.tensor(self.model.beta_ln1_l2_all)))
            # self.log("gamma_ln2_l2_all_mean", torch.mean(torch.tensor(self.model.gamma_ln2_l2_all)))
            # self.log("beta_ln2_l2_all_mean", torch.mean(torch.tensor(self.model.beta_ln2_l2_all)))
            self.log("val_loss", loss)
            self.log("val_acc", acc)

            return loss
        def test_step(self, batch, batch_idx):
            img, label = batch
            out = self(img)
            loss = self.criterion(out, label)
            acc = torch.eq(out.argmax(-1), label).float().mean()

            # Log test metrics
            self.log("test_loss", loss, on_epoch=True)
            self.log("test_acc", acc, on_epoch=True)

            return loss

        def _log_image(self, image):
            grid = torchvision.utils.make_grid(image, nrow=4)
            self.logger.experiment.log_image(grid.permute(1, 2, 0))
            print("[INFO] LOG IMAGE!!!")

    if args["api_key"]:
        print("[INFO] Log with Comet.ml!")
        logger = pl.loggers.CometLogger(
            api_key=args["api_key"],
            save_dir=f"logs/lys_{num_layers}/bs_{batch_size}/uniform_init/Ln_Af_true/grad_clip_{grad_clip}/{args['dataset']}/lr_{args['lr']}/seed_{args['seed']}",
            project_name=args["project_name"],
            experiment_name=experiment_name,
        )
        refresh_rate = 0
    else:
        print("[INFO] Log with CSV")
        logger = pl.loggers.CSVLogger(
            save_dir=f"logs/lys_{num_layers}/bs_{batch_size}/uniform_init/Ln_Af_true/grad_clip_{grad_clip}/{args['dataset']}/lr_{args['lr']}/seed_{args['seed']}",
            name=experiment_name,
        )
        refresh_rate = 1
    net = Net(args)
    if args["dropout"] == 0 or not args["dr_layers"] or args["grad_clip"] == np.inf:
        print("grad clip not used")
        trainer = pl.Trainer(
            precision=args["precision"],
            fast_dev_run=args["dry_run"],
            devices=devices,
            accelerator=accelerator,
            benchmark=args["benchmark"],
            logger=logger,
            max_epochs=args["max_epochs"],
            enable_model_summary=True,
            log_every_n_steps=50,
        )
    else:
        print("grad clip used")
        trainer = pl.Trainer(
            precision=args["precision"],
            fast_dev_run=args["dry_run"],
            devices=devices,
            accelerator=accelerator,
            benchmark=args["benchmark"],
            logger=logger,
            max_epochs=args["max_epochs"],
            enable_model_summary=True,
            gradient_clip_val=None if args["grad_clip"] == "inf" else args["grad_clip"],
            log_every_n_steps=50,
        )
    trainer.fit(model=net, train_dataloaders=train_dl, val_dataloaders=val_dl)
    trainer.test(model=net, dataloaders=test_dl)

    print("[INFO] Training completed.")
    if not args["dry_run"]:
        print("[INFO] Saving the model weights...")
        model_path = f"weights/lys_{num_layers}/bs_{batch_size}/uniform_init/Ln_Af_true/grad_clip_{grad_clip}/{args['dataset']}/lr_{args['lr']}/seed_{args['seed']}/{experiment_name}.pth"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(net.state_dict(), model_path)
        if args["api_key"]:
            logger.experiment.log_asset(
                file_name=experiment_name, file_data=model_path
            )

    if not args["api_key"]:  # only CSVLogger writes metrics.csv locally
        log_dir = logger.log_dir  # e.g. logs/layers_1/batch_size_10/.../version_0
        metrics_path = os.path.join(log_dir, "metrics.csv")
        if os.path.exists(metrics_path):
            print(f"[INFO] Generating plots from {metrics_path}")
            create_all_component_plots(metrics_path)
        else:
            print(f"[WARNING] No metrics.csv found at {metrics_path}")


if __name__ == "__main__":
    fire.Fire(main)
