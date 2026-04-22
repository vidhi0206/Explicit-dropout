# OadTR
Explicit Dropout: Deterministic Regularization for Transformer Architectures 


## Dependencies
numpy==2.2.6 \
scipy==1.15.3 \
scikit-learn==1.7.2 \
pillow==12.1.0 \
tqdm==4.67.1 \
torch==2.9.1 \
torchvision==0.24.1 \
triton==3.5.1\
continual-inference==0.17.1\
continual-transformers==0.4.1\
tensorboard-logger==0.1.0\
sympy==1.14.0\
networkx==3.4.2\
mpmath==1.3.0\
jinja2==3.1.6\
filelock==3.20.3\
fsspec==2026.1.0\
protobuf==6.33.4\
typing-extensions==4.15.0\
six==1.17.0


# Prepare
* Unzip the anno file "./data/anno_thumos.zip"
Download the feature[ THUMOS14-Kinetics feature](https://drive.google.com/file/d/1jk6eiILBISd3GvG_ZNX8kop-DNSZZPXF/view)
* Download the feature [THUMOS14-Anet feature](https://drive.google.com/file/d/1Ms709_RSfT2lezPp-0TTkSJCfF-XLeOk/view) 

When you have downloaded and placed the THUMOS featues under ~/data, you can select the features by appending the following to your python command:

ActivityNet (default):
```sh
--feature Anet2016_feature_v2 --dim_feature 3072
```
Kinetics:
```sh
--feature V3 --dim_feature 4096
```

# Training
```sh
python main.py --num_layers 2 --enc_layers 64 --feature V3 --dim_feature 4096 --drop_mha drop_none --dr_mha Q --dr_mlp_mode 2 --Lambda 0.001 --dropout_rate 0.2 --attn_dropout_rate 0.2 --Gamma 0.05 --seed 20 --lr 0.001
```

Different values for drop_mha
```
drop_attn = drop attention, dropout before multiplying with V but after softmax
drop_k = dropout on key (dropkey)
drop_q = dropout on query
drop_v = dropout on value
drop_k&q = dropout on key and query
dropkey = dropout on product of key and query (right before softmax)
drop_out = standard dropout after multiplying with V
drop_none = no dropout 
no dropout will be applied when dropout rate is 0.0 or none of the above options is selected
```
Different values for dr_mha
```
Q,K,V,none,capq,capk,capv(dropout regularizer from paper Dropout: Explicit Forms and Capacity Control)
```
Different values for dr_mlp_mode
```
0= both layers of mlp will use nn.dropout, 1= no layer will use dropout, 2 = both layers will use dr_mlp_dropout 3 = both layers will use cap dropout from paper Dropout: Explicit Forms and Capacity Control
```