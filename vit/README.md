# ViT-CIFAR

Impliments the implicit dropout on VIT architecture.

## 1. Quick Start

1. **Install Dependencies**
```sh
bash -i install.sh
```
## Run
for single experiment with normal dropout
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --batch-size 1 --Lambda_dropout 0.01 --LN_mode 0 --ln_mean 0.4 --ln_std 0.2 --dataset c10 --label-smoothing --autoaugment --num-layers 1 --dropout 0.3 --grad_clip inf --max-epochs 300 --dr_trans_name normal --dr_mlp_mode 3 
```
for single experiment with dropout on q
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --batch-size 1 --Lambda_dropout 0.01 --LN_mode 0 --ln_mean 0.4 --ln_std 0.2 --dataset c10 --label-smoothing --autoaugment --num-layers 1 --dr_layers 0 --dropout 0.3 --grad_clip inf --max-epochs 300 --dr_trans_name dr_Q --dr_mlp_mode 3 
```
for single experiment with dropout on k
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --batch-size 1 --Lambda_dropout 0.01 --LN_mode 0 --ln_mean 0.4 --ln_std 0.2 --dataset c10 --label-smoothing --autoaugment --num-layers 1 --dr_layers 0 --dropout 0.3 --grad_clip inf --max-epochs 300 --dr_trans_name dr_K --dr_mlp_mode 3 
```
for single experiment with dropout on v
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --batch-size 1 --Lambda_dropout 0.01 --LN_mode 0 --ln_mean 0.4 --ln_std 0.2 --dataset c10 --label-smoothing --autoaugment --num-layers 1 --dr_layers 0 --dropout 0.3 --grad_clip inf --max-epochs 300 --dr_trans_name dr_V --dr_mlp_mode 3 
```
for single experiment with dropout on mlp layer
```sh
CUDA_VISIBLE_DEVICES=1 >python main.py --batch-size 10 --Lambda_dropout 0.01 --LN_mode 0 --ln_mean 0.4 --ln_std 0.2 --dataset c10 --label-smoothing --autoaugment --num-layers 1 --dr_layers 0 --dropout 0.3 --grad_clip inf --max-epochs 300 --dr_trans_name dr_v --dr_mlp_mode 0
```

for experiment in batches run modeling.sh using the following command
```sh
bash -i modeling.sh 2 256 inf
```
where
`2 - gpu number`, 
`256 - batch size`, 
`inf - gradient clipping`, 

## 5. Ref.
* ["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", Dosovitskiy, A., et. al, (ICLR'21) ](https://openreview.net/forum?id=YicbFdNTTy)
    * Vision Transformer paper.

* ["TransGAN: Two Transformers Can Make One Strong GAN", Jiang, Y., et. al, (2021)](https://arxiv.org/abs/2102.07074)
    * This repo is inspired by the discriminator of TransGAN.

* ["Training data-efficient image transformers & distillation through attention", Touvron, H., et. al, (2021)](https://arxiv.org/abs/2012.12877)
    * Some tricks comes from this paper.