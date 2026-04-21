from typing import List
import torch
import torch.nn as nn
import torchsummary

from layers import DRTransformerEncoder, TransformerEncoder
from typing import List


class ViT(nn.Module):
    def __init__(
        self,
        in_c: int = 3,
        num_classes: int = 10,
        img_size: int = 32,
        patch: int = 8,
        dropout: float = 0.0,
        num_layers: int = 7,
        hidden: int = 384,
        mlp_hidden: int = 384 * 4,
        head: int = 8,
        is_cls_token: bool = True,
        dr_layers: List[int] = [],
        ln_mode=0,
        drop_mha="drop_none",
        dr_mha="none",
        dr_mlp_mode=0,
    ):
        super(ViT, self).__init__()
        # hidden=384

        self.dr_mha = dr_mha
        self.dr_mlp_mode = dr_mlp_mode

        self.ln_mode = ln_mode
        self.count_infinite_tr = 0
        self.patch = patch  # number of patches in one row(or col)
        self.is_cls_token = is_cls_token
        self.patch_size = img_size // self.patch
        f = (img_size // self.patch) ** 2 * 3  # 48 # patch vec length
        num_tokens = (self.patch**2) + 1 if self.is_cls_token else (self.patch**2)

        self.emb = nn.Linear(f, hidden)  # (b, n, f)
        self.cls_token = (
            nn.Parameter(torch.randn(1, 1, hidden)) if is_cls_token else None
        )
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, hidden))
        enc_list = [
            (
                DRTransformerEncoder(
                    hidden,
                    mlp_hidden=mlp_hidden,
                    dropout=dropout,
                    head=head,
                    ln_mode=ln_mode,
                    drop_mha=drop_mha,
                    dr_mha=dr_mha,
                    dr_mlp_mode=dr_mlp_mode,
                )
                if _ in dr_layers
                else TransformerEncoder(
                    hidden,
                    mlp_hidden=mlp_hidden,
                    dropout=dropout,
                    head=head,
                    ln_mode=ln_mode,
                    drop_mha=drop_mha,
                    dr_mha=dr_mha,
                    dr_mlp_mode=dr_mlp_mode,
                )
            )
            for _ in range(num_layers)
        ]
        print(enc_list)
        self.enc = nn.Sequential(*enc_list)
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, num_classes)  # for cls_token
        )
        
        self.batch_qk_weights = []
        self.criterion_tr = []
        self.gamma_ln1_layer1 = 0.0
        self.beta_ln1_layer1 = 0.0
        self.gamma_ln2_layer1 = 0.0
        self.beta_ln2_layer1 = 0.0
        self.gamma_ln1_l2_dr = []
        self.beta_ln1_l2_dr = []
        self.gamma_ln2_l2_dr = []
        self.beta_ln2_l2_dr = []
        self.gamma_ln1_l2_all = []
        self.beta_ln1_l2_all = []
        self.gamma_ln2_l2_all = []
        self.beta_ln2_l2_all = []

    def forward(self, x):
        
        self.batch_qk_weights = []
        self.criterion_tr = []
        self.count_infinite_tr = 0
        self.l2_wq_T_wk_X_T = 0
        self.l2_wq_T_wk = 0
        self.l2_r_lambda = 0
        self.l2_lambda = 0
        self.l2_R = 0
        self.l2_P = 0
        self.X_T_X = 0
        self.gamma_ln1_layer1 = 0.0
        self.beta_ln1_layer1 = 0.0
        self.gamma_ln2_layer1 = 0.0
        self.beta_ln2_layer1 = 0.0
        self.gamma_ln1_l2_dr = []
        self.beta_ln1_l2_dr = []
        self.gamma_ln2_l2_dr = []
        self.beta_ln2_l2_dr = []
        self.gamma_ln1_l2_all = []
        self.beta_ln1_l2_all = []
        self.gamma_ln2_l2_all = []
        self.beta_ln2_l2_all = []
        out = self._to_words(x)
        out = self.emb(out)
        if self.is_cls_token:
            out = torch.cat([self.cls_token.repeat(out.size(0), 1, 1), out], dim=1)
        out = out + self.pos_emb
        # out = self.enc(out)
        first_layer = self.enc[0]
        for layer in self.enc:

            out = layer(out)
            if layer is first_layer:
                self.gamma_ln1_layer1 = torch.norm(layer.la1.weight)
                self.beta_ln1_layer1 = torch.norm(layer.la1.bias)
                self.gamma_ln2_layer1 = torch.norm(layer.la2.weight)
                self.beta_ln2_layer1 = torch.norm(layer.la2.bias)
            self.gamma_ln1_l2_all.append(torch.norm(layer.la1.weight))
            self.beta_ln1_l2_all.append(torch.norm(layer.la1.bias))
            self.gamma_ln2_l2_all.append(torch.norm(layer.la2.weight))
            self.beta_ln2_l2_all.append(torch.norm(layer.la2.bias))
            
            self.batch_qk_weights.append(
                torch.norm(layer.msa.q.weight.T @ layer.msa.k.weight)
            )
            if hasattr(layer.mlp[0], "tr"):
                self.criterion_tr.append(layer.mlp[0].tr)
                self.count_infinite_tr += layer.mlp[0].count_infinite_tr

            if hasattr(layer.mlp[2], "tr"):
                self.criterion_tr.append(layer.mlp[2].tr)           
                self.count_infinite_tr += layer.mlp[2].count_infinite_tr
                
            if isinstance(layer, DRTransformerEncoder):
                if self.ln_mode == 0:
                    self.gamma_ln1_l2_dr.append(torch.norm(layer.la1.weight))
                    self.gamma_ln2_l2_dr.append(torch.norm(layer.la2.weight))
                    self.beta_ln1_l2_dr.append(torch.norm(layer.la1.bias))
                    self.beta_ln2_l2_dr.append(torch.norm(layer.la2.bias))
                    # self.l2_la2_weights = torch.norm(layer.la2.weight)
                elif self.ln_mode == 1:
                    self.gamma_ln1_l2_dr.append(torch.norm(layer.la1.weight))
                    self.beta_ln1_l2_dr.append(torch.norm(layer.la1.bias))
                else:
                    self.gamma_ln2_l2_dr.append(torch.norm(layer.la2.weight))
                    self.beta_ln2_l2_dr.append(torch.norm(layer.la2.bias))

                #self.count_infinite_tr += layer.mlp.count_infinite_tr
                self.l2_wq_T_wk_X_T += layer.msa.l2_wq_T_wk_X_T
                self.l2_wq_T_wk += layer.msa.l2_wq_T_wk
                self.l2_r_lambda += layer.msa.l2_r_lambda
                self.l2_lambda += layer.msa.l2_lambda
                self.l2_R += layer.msa.l2_R
                self.X_T_X += layer.msa.X_T_X
                self.l2_P += layer.msa.l2_P 
                if self.dr_mha == "capq":
                    self.criterion_tr.append(layer.msa.q.tr) 
                    self.count_infinite_tr += layer.msa.q.count_infinite_tr
                elif self.dr_mha == "capk":
                    self.criterion_tr.append(layer.msa.k.tr) 
                    self.count_infinite_tr += layer.msa.k.count_infinite_tr
                elif self.dr_mha == "capv":
                    self.criterion_tr.append(layer.msa.v.tr) 
                    self.count_infinite_tr += layer.msa.v.count_infinite_tr
                else:
                    self.criterion_tr.append(layer.msa.tr)             
                    self.count_infinite_tr += layer.msa.count_infinite_tr
    
        if self.is_cls_token:
            out = out[:, 0]
        else:
            out = out.mean(1)
        out = self.fc(out)
        return out

    def _to_words(self, x):
        """
        (b, c, h, w) -> (b, n, f)
        """
        out = (
            x.unfold(2, self.patch_size, self.patch_size)
            .unfold(3, self.patch_size, self.patch_size)
            .permute(0, 2, 3, 4, 5, 1)
        )
        out = out.reshape(x.size(0), self.patch**2, -1)
        return out


if __name__ == "__main__":
    b, c, h, w = 4, 3, 32, 32
    x = torch.randn(b, c, h, w)
    net = ViT(
        in_c=c,
        num_classes=10,
        img_size=h,
        patch=16,
        dropout=0.3,
        num_layers=1,
        hidden=384,
        head=12,
        mlp_hidden=384,
        is_cls_token=False,
    )
    out = net(x)
    # out.mean().backward()
    # torchsummary.summary(net, (c, h, w))
    for key, value in net.state_dict().items():
        print(key, value.shape)
