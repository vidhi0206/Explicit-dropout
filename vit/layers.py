import torch
import torch.nn as nn
import torch.nn.functional as F
import torchsummary
import numpy as np
from torch import Tensor
from torch.nn.parameter import Parameter
from torch.nn import init
import math


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        feats: int,
        mlp_hidden: int,
        head: int = 8,
        dropout: float = 0.0,
        ln_mode=0,
        drop_mha="drop_none",
        dr_mha="none",
        dr_mlp_mode=0,
    ):
        super(TransformerEncoder, self).__init__()
        self.la1 = (
            nn.LayerNorm(feats, elementwise_affine=True)
            if (ln_mode == 0 or ln_mode == 1)
            else nn.Identity()
        )
        self.msa = MultiHeadSelfAttention(feats, head=head, dropout=dropout, drop_mha=drop_mha)
        self.la2 = (
            nn.LayerNorm(feats, elementwise_affine=True)
            if (ln_mode == 0 or ln_mode == 2)
            else nn.Identity()
        )
        self.mlp = nn.Sequential(
            nn.Linear(feats, mlp_hidden)if (dr_mlp_mode == 0 or dr_mlp_mode == 1) else Linear_dr(feats, mlp_hidden, bias=True, dropout=dropout),
            (
                nn.Dropout(dropout)
                if (dr_mlp_mode == 0)
                else nn.Identity()
            ),
            nn.GELU(),            
             nn.Linear(feats, mlp_hidden)if (dr_mlp_mode == 0 or dr_mlp_mode == 1) else Linear_dr(feats, mlp_hidden, bias=True, dropout=dropout),
            (
                nn.Dropout(dropout)
                if (dr_mlp_mode == 0)
                else nn.Identity()
            ),
            nn.GELU(),
        )

    def forward(self, x):
        out = self.msa(self.la1(x)) + x
        out = self.mlp(self.la2(out)) + out
        return out


class DRTransformerEncoder(nn.Module):
    def __init__(
        self,
        feats: int,
        mlp_hidden: int,
        head: int = 8,
        dropout: float = 0.3,
        ln_mode=0,
        drop_mha="drop_none",
        dr_mha="none",
        dr_mlp_mode=0,
    ):
        super(DRTransformerEncoder, self).__init__()
        self.la1 = (
            nn.LayerNorm(feats, elementwise_affine=True)
            if (ln_mode == 0 or ln_mode == 1)
            else nn.Identity()
        )
        self.msa = DRMultiHeadSelfAttention(
            feats, head=head, dropout=dropout, dr_mha=dr_mha
        )
        self.la2 = (
            nn.LayerNorm(feats, elementwise_affine=True)
            if (ln_mode == 0 or ln_mode == 2)
            else nn.Identity()
        )
        if dr_mlp_mode in (0, 1):
            LinearLayer = nn.Linear(feats, mlp_hidden)
        elif dr_mlp_mode == 2:
            LinearLayer = Linear_dr(feats, mlp_hidden, bias=True, dropout=dropout)
        elif dr_mlp_mode == 3:
            LinearLayer = Linear_dr_cap(feats, mlp_hidden, bias=True, dropout=dropout)
        else:
            raise ValueError(f"Unsupported dr_mlp_mode: {dr_mlp_mode}")
        self.mlp =nn.Sequential(
            LinearLayer,
            (
                nn.Dropout(dropout)
                if (dr_mlp_mode == 0)
                else nn.Identity()
            ),
            nn.GELU(),            
            LinearLayer,
            (
                nn.Dropout(dropout)
                if (dr_mlp_mode == 0)
                else nn.Identity()
            ),
            nn.GELU(),
        )

    def forward(self, x):
        out = self.msa(self.la1(x)) + x
        out = self.mlp(self.la2(out)) + out
        return out


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, feats: int, head: int = 8, dropout: float = 0.0, drop_mha="drop_none"):
        super(MultiHeadSelfAttention, self).__init__()
        self.head = head
        self.feats = feats
        self.sqrt_d = self.feats**0.5

        self.q = nn.Linear(feats, feats, bias=False)
        self.k = nn.Linear(feats, feats, bias=False)
        self.v = nn.Linear(feats, feats, bias=False)

        self.o = nn.Linear(feats, feats, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.drop_mha = drop_mha
        self.drop_ratio = dropout

    def forward(self, x):
        b, n, f = x.size()
        q = self.q(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)
        k = self.k(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)
        v = self.v(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)
        if self.drop_mha=="drop_k":
            k = self.dropout(k)
        elif self.drop_mha=="drop_q":
            q = self.dropout(q) 
        elif self.drop_mha=="drop_v":
            v = self.dropout(v)
        elif self.drop_mha=="drop_k&q":
            q = self.dropout(q)
            k = self.dropout(k)
        
        if self.drop_mha=="dropkey":
            score = torch.einsum("bhif, bhjf->bhij", q, k) / self.sqrt_d #(b,h,n,n)
            m_r = torch.ones_like(score) * self.drop_ratio
            score = score + torch.bernoulli(m_r) * -1e12
            score = F.softmax(score, dim=-1)  # (b,h,n,n)
            attn = torch.einsum("bhij, bhjf->bihf", score, v)  # (b,n,h,f//h)
            o = self.o(attn.flatten(2))
            return o
        if self.drop_mha=="drop_attn":
            score = F.softmax(torch.einsum("bhif, bhjf->bhij", q, k)/self.sqrt_d, dim=-1) #(b,h,n,n)
            m_r = torch.ones_like(score) * self.drop_ratio
            score = score * torch.bernoulli(m_r)
            row_sum = score.sum(dim=-1, keepdim=True)
            score /= row_sum
            attn = torch.einsum("bhij, bhjf->bihf", score, v) #(b,n,h,f//h)
            o=self.o(attn.flatten(2))
            return o
        if self.drop_mha=="drop_out":
            score = F.softmax(
                torch.einsum("bhif, bhjf->bhij", q, k) / self.sqrt_d, dim=-1
            )  # (b,h,n,n)
            attn = torch.einsum("bhij, bhjf->bihf", score, v)  # (b,n,h,f//h)
            o = self.dropout(self.o(attn.flatten(2)))
            return o
        

        score = F.softmax(
            torch.einsum("bhif, bhjf->bhij", q, k) / self.sqrt_d, dim=-1
        )  # (b,h,n,n)
        attn = torch.einsum("bhij, bhjf->bihf", score, v)  # (b,n,h,f//h)
        o = self.o(attn.flatten(2))
        return o


class DRMultiHeadSelfAttention(nn.Module):
    def __init__(
        self, feats: int, head: int = 8, dropout: float = 0.3, dr_mha="none"
    ):
        super(DRMultiHeadSelfAttention, self).__init__()
        self.head = head
        self.feats = feats
        self.sqrt_d = self.feats**0.5
        self.dr_ratio = dropout
        self.dr_mha = dr_mha

        self.q = Linear_dr_cap(feats, feats, bias=True, dropout=dropout) if dr_mha == "capq" else nn.Linear(feats, feats, bias=False)
        self.k = Linear_dr_cap(feats, feats, bias=True, dropout=dropout) if dr_mha == "capk" else nn.Linear(feats, feats, bias=False)
        self.v = Linear_dr_cap(feats, feats, bias=True, dropout=dropout) if dr_mha == "capv" else nn.Linear(feats, feats, bias=False)

        self.o = nn.Linear(feats, feats, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("P", self.compute_P(feats, dropout))
        self.tr = 0
        self.count_infinite_tr = 0
        self.l2_wq_T_wk_X_T = 0
        self.l2_wq_T_wk = 0
        self.l2_r_lambda = 0
        self.l2_lambda = 0
        self.l2_R = 0
        self.X_T_X = 0
        self.l2_P = 0

    def forward(self, x):
        b, n, f = x.size()
        q = self.q(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)
        k = self.k(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)
        v = self.v(x).view(b, n, self.head, self.feats // self.head).transpose(1, 2)

        score = F.softmax(
            torch.einsum("bhif, bhjf->bhij", q, k) / self.sqrt_d, dim=-1
        )  # (b,h,n,n)
        attn = torch.einsum("bhij, bhjf->bihf", score, v)  # (b,n,h,f//h)
        o = self.o(attn.flatten(2))
        if self.dr_mha == "Q":
            self.tr = self.compute_dr_Q(x)
        elif self.dr_mha == "K":
            self.tr = self.compute_dr_K(x)
        elif self.dr_mha == "V":
            self.tr = self.compute_dr_V(x)
        elif self.dr_mha == "AV":
            self.tr = self.compute_dr_AV(x, attn)
        else:
            self.tr = 0
        return o

    def compute_dr_Q(self, X):
        batch_size, num_tokens, num_features = X.shape
        device = X.device

        X_T = X.transpose(1, 2)
        R = torch.bmm(X_T, X).to(device)
        self.X_T_X = torch.norm(R, dim=(1, 2))[0]
        R.mul_(self.P)
        self.l2_P = torch.norm(self.P)
        wk = self.k.weight  # Shape: (num_features, num_features)
        wq = self.q.weight  # Shape: (num_features, num_features)
        lambda1 = wq.T @ wk  # Shape: (num_features, num_features)
        self.l2_wq_T_wk = torch.norm(lambda1)
        Omega = torch.bmm(lambda1.unsqueeze(0).expand(batch_size, -1, -1), X_T).to(
            device
        )
        Lambda = torch.bmm(Omega, Omega.transpose(1, 2))
        R_lambda = torch.bmm(R, Lambda)
        self.l2_wq_T_wk_X_T = torch.norm(Omega, dim=(1, 2))[0]
        self.l2_r_lambda = torch.norm(R_lambda, dim=(1, 2))[0]
        self.l2_lambda = torch.norm(Lambda, dim=(1, 2))[0]
        self.l2_R = torch.norm(R, dim=(1, 2))[0]
        count_infinite_tr = torch.isinf(R_lambda).any(dim=(1, 2)) | torch.isnan(
            R_lambda
        ).any(dim=(1, 2))
        self.count_infinite_tr += count_infinite_tr.sum().item()
        tr = torch.abs(torch.einsum("bii->b", R_lambda)) / num_tokens
        tr[count_infinite_tr] = 0  # Set trace to zero where infinite values are found
        return tr.sum()

    def compute_dr_K(self, X):
        batch_size, num_tokens, num_features = X.shape
        device = X.device

        X_T = X.transpose(1, 2)
        R = torch.bmm(X_T, X).to(device)
        self.X_T_X = torch.norm(R, dim=(1, 2))[0]
        R.mul_(self.P)
        self.l2_P = torch.norm(self.P)
        wk = self.k.weight  # Shape: (num_features, num_features)
        wq = self.q.weight  # Shape: (num_features, num_features)
        lambda1 = wk.T @ wq  # Shape: (num_features, num_features)
        self.l2_wq_T_wk = torch.norm(lambda1)
        Omega = torch.bmm(lambda1.unsqueeze(0).expand(batch_size, -1, -1), X_T).to(
            device
        )
        Lambda = torch.bmm(Omega, Omega.transpose(1, 2))
        R_lambda = torch.bmm(R, Lambda)
        self.l2_wq_T_wk_X_T = torch.norm(Omega, dim=(1, 2))[0]
        self.l2_r_lambda = torch.norm(R_lambda, dim=(1, 2))[0]
        self.l2_lambda = torch.norm(Lambda, dim=(1, 2))[0]
        self.l2_R = torch.norm(R, dim=(1, 2))[0]
        count_infinite_tr = torch.isinf(R_lambda).any(dim=(1, 2)) | torch.isnan(
            R_lambda
        ).any(dim=(1, 2))
        self.count_infinite_tr += count_infinite_tr.sum().item()
        tr = torch.abs(torch.einsum("bii->b", R_lambda)) / num_tokens
        tr[count_infinite_tr] = 0  # Set trace to zero where infinite values are found
        return tr.sum()

    def compute_dr_V(self, X):
        batch_size, num_tokens, num_features = X.shape
        device = X.device

        X_T = X.transpose(1, 2)
        R = torch.bmm(X_T, X).to(device)
        self.X_T_X = torch.norm(R, dim=(1, 2))[0]
        R.mul_(self.P)
        self.l2_P = torch.norm(self.P)

        wv = self.v.weight  # Shape: (num_features, num_features)
        self.l2_wq_T_wk = torch.norm(wv)
        Omega = wv.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        Lambda = torch.bmm(Omega.transpose(1, 2),Omega)
        R_lambda = torch.bmm(R, Lambda)
        self.l2_wq_T_wk_X_T = torch.norm(Omega, dim=(1, 2))[0]
        self.l2_r_lambda = torch.norm(R_lambda, dim=(1, 2))[0]
        self.l2_lambda = torch.norm(Lambda, dim=(1, 2))[0]
        self.l2_R = torch.norm(R, dim=(1, 2))[0]
        count_infinite_tr = torch.isinf(R_lambda).any(dim=(1, 2)) | torch.isnan(
            R_lambda
        ).any(dim=(1, 2))
        self.count_infinite_tr += count_infinite_tr.sum().item()
        tr = torch.abs(torch.einsum("bii->b", R_lambda)) / num_tokens
        tr[count_infinite_tr] = 0  # Set trace to zero where infinite values are found
        return tr.sum()

    def compute_dr_AV(self, X,A):
        B, N, C = X.shape
        H = self.head
        d = C // H
        device = X.device

        # ----- split X per head -----
        X_h = X.view(B, N, H, d).permute(0, 2, 1, 3)       # B,H,N,d
        X_h = X_h.reshape(B * H, N, d)                     # BH,N,d

        # ----- reshape attention -----
        A_h = A.reshape(B * H, N, N)                       # BH,N,N

        # ----- AX = A X -----
        AX = torch.bmm(A_h, X_h)                           # BH,N,d

        # ----- X^T A^T A X = (AX)^T (AX) -----
        AX_T = AX.transpose(1, 2)                          # BH,d,N
        R = torch.bmm(AX_T, AX)                            # BH,d,d
        P2 = (self.P[:d, :d] ** 2).to(device)
        R = R * P2

        # ----- v weight transformation -----
        wv = self.v.weight  # H,d,d
        Lambda = torch.bmm(wv.transpose(1, 2), wv).repeat(B, 1, 1)  # BH,d,d
        R_lambda = torch.bmm(R, Lambda)                      # BH,d,d

        # ----- compute trace, handle inf/nan -----
        tr = torch.einsum("bii->b", R_lambda) / N           # BH
        bad_mask = torch.isnan(tr) | torch.isinf(tr)
        tr[bad_mask] = 0
        final_tr = tr.sum().item()
        total_bad = bad_mask.sum().item()

        # ----- compute norms -----
        self.l2_lambda = torch.norm(Lambda)
        self.l2_R = torch.norm(R)
        self.l2_r_lambda = torch.norm(R_lambda)
        self.X_T_X = torch.norm(X)
        self.l2_P = torch.norm(self.P)
        
        self.count_infinite_tr += total_bad
        return final_tr

    def compute_P(self, D, drop_ratio):
        P = np.full((D, D), drop_ratio**2)

        return torch.from_numpy(P).float()


class Linear_dr(nn.Module):

    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dropout=0.0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.register_buffer("P", self.compute_P(self.in_features, dropout))
        self.tr = 0
        self.count_infinite_tr = 0
        self.l2_wq_T_wk_X_T = 0
        self.l2_wq_T_wk = 0
        self.l2_r_lambda = 0
        self.l2_lambda = 0
        self.l2_R = 0
        self.X_T_X = 0
        self.l2_P = 0

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        self.tr = self.compute_dr_mlp(input)
        return F.linear(input, self.weight, self.bias)

    def compute_dr_mlp(self, X):
        batch_size, num_tokens, num_features = X.shape
        device = X.device

        X_T = X.transpose(1, 2)
        R = torch.bmm(X_T, X).to(device)
        self.X_T_X = torch.norm(R, dim=(1, 2))[0]
        R.mul_(self.P)
        self.l2_P = torch.norm(self.P)

        w = self.weight  # Shape: (num_features, num_features)
        self.l2_wq_T_wk = torch.norm(w)
        Omega = w.unsqueeze(0).expand(batch_size, -1, -1).to(device)
        Lambda = torch.bmm(Omega.transpose(1, 2), Omega)
        R_lambda = torch.bmm(R, Lambda)
        self.l2_wq_T_wk_X_T = torch.norm(Omega, dim=(1, 2))[0]
        self.l2_r_lambda = torch.norm(R_lambda, dim=(1, 2))[0]
        self.l2_lambda = torch.norm(Lambda, dim=(1, 2))[0]
        self.l2_R = torch.norm(R, dim=(1, 2))[0]
        count_infinite_tr = torch.isinf(R_lambda).any(dim=(1, 2)) | torch.isnan(
            R_lambda
        ).any(dim=(1, 2))
        self.count_infinite_tr += count_infinite_tr.sum().item()
        tr = torch.abs(torch.einsum("bii->b", R_lambda)) / num_tokens
        tr[count_infinite_tr] = 0  # Set trace to zero where infinite values are found
        return tr.sum()

    def compute_P(self, D, drop_ratio):
        P = np.full((D, D), drop_ratio**2)
        # p = np.array([drop_ratio] * D).reshape(-1, 1)
        # one = np.ones([D, 1])
        # I = np.eye(D)
        # P = torch.from_numpy(((p @ p.T) * (one @ one.T - I)) + ((p @ one.T) * I))
        return torch.from_numpy(P).float()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Linear_dr_cap(nn.Module):

    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dropout=0.0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.empty((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()
        self.P = dropout
        self.tr = 0
        self.count_infinite_tr = 0
        self.l2_wq_T_wk_X_T = 0
        self.l2_wq_T_wk = 0
        self.l2_r_lambda = 0
        self.l2_lambda = 0
        self.l2_R = 0
        self.X_T_X = 0
        self.l2_P = 0

    def reset_parameters(self) -> None:
        # Setting a=sqrt(5) in kaiming_uniform is the same as initializing with
        # uniform(-1/sqrt(in_features), 1/sqrt(in_features)). For details, see
        # https://github.com/pytorch/pytorch/issues/57109
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        self.tr = self.compute_dr_mlp(input)
        return F.linear(input, self.weight, self.bias)

    def compute_dr_mlp(self, X):
        """
        Computes the dropout-style diagonal regularizer R:
        
        R = (p / (1 - p)) * sum_i E[x_i^2] * sum_o W_{oi}^2
        """

        # input shape: (B, N, D) or (B, D)
        if X.dim() == 3:
            # average over batch and sequence
            x2_mean = (X ** 2).mean(dim=(0, 1))   # (D,)
        elif X.dim() == 2:
            # average over batch only
            x2_mean = (X ** 2).mean(dim=0)        # (D,)
        else:
            raise ValueError("Unsupported input shape")

        # sum over output dimension
        w2_sum = (self.weight ** 2).sum(dim=0)        # (D,)
        # dropout coefficient
        coeff = self.P / (1.0 - self.P + 1e-12 ) if self.P > 0 else 0.0

        R = coeff * torch.sum(x2_mean * w2_sum)

        return R

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"



class MultiHeadDepthwiseSelfAttention(nn.Module):
    def __init__(self, feats: int, head: int = 8, dropout: float = 0):
        super(MultiHeadDepthwiseSelfAttention, self).__init__()
        ...

    def forward(self, x): ...


if __name__ == "__main__":
    b, n, f = 4, 16, 128
    x = torch.randn(b, n, f).to("cuda")
    # net = MultiHeadSelfAttention(f).to("cuda")
    net = DRTransformerEncoder(f, mlp_hidden=384 * 4).to("cuda")

    # net = DRTransformerEncoder(f,mlp_hidden=384*4)
    # torchsummary.summary(net, (n,f))
    out = net(x)
    print(out.shape)

