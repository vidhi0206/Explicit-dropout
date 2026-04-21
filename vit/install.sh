#!/bin/bash -i

conda create -n drd python=3.10
conda activate drd

# module load cuda/12.5

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
pip install git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git
pip install git+https://github.com/PyTorchLightning/pytorch-lightning