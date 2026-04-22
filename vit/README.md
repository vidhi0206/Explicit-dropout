# ViT-CIFAR

Impliments the implicit and explicit dropouts on VIT architecture.

## 1. Quick Start

1. **Install Dependencies**
```sh
bash -i install.sh
```
Please create folders named "weights" and "logs" in the folder "vit" before running the models.
## Run
for single experiment with dropkey dropout
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha dropkey --dr-mha none --dr-mlp-mode 0 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42 
```
for single experiment with dropout on q
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha Q --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42 
```
for single experiment with dropout on k
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha K --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42  
```
for single experiment with dropout on v
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha V --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42 
```
or
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha AV --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42  
```

for single experiment with nn.dropout dropout on mlp layer
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha none --dr-mlp-mode 0 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42  
```
for single experiment with dropout on q given by Arora etal. 
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha capq --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42 
```
for single experiment with dropout on k given by Arora etal. 
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha capk --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42  
```
for single experiment with dropout on  given by Arora etal. 
```sh
CUDA_VISIBLE_DEVICES=1 python main.py --dataset c10 --batch-size 128 --num-layers 7 --drop-mha drop_none --dr-mha capv --dr-mlp-mode 2 --dr-layers 0,1,2,3,4,5,6 --Lambda_dropout 0.001 --dropout 0.2 --grad-clip inf --max-epochs 200 --device cuda:0 --label-smoothing --autoaugment --lr 0.001 --seed 42 
```

for experiment in batches run modeling.py using the following command
```sh
python modeling.py
```
