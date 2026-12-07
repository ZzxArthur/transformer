import math
import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F

CrossAttention = importlib.import_module(
    "06_cross_attention"
).CrossAttention


class DecoderBlock(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()
        self.multi_Qhead_projected = nn.Linear(d_model, d_model, bias=False)
        self.multi_Khead_projected = nn.Linear(d_model, d_model, bias=False)
        self.multi_Vhead_projected = nn.Linear(d_model, d_model, bias=False)

        self.model = CrossAttention(d_model=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.FFN = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=4*d_model),
            nn.ReLU(),
            nn.Linear(in_features=4*d_model, out_features=d_model)
        )

        self.attention_projected = nn.Linear(in_features=d_model, out_features=d_model)

    def forward(self, x, memory):
        B, T, D = x.shape
        H = 2
        head_dim = D // H

        multi_Q_projection = self.multi_Qhead_projected(x)
        Q_projection = multi_Q_projection.reshape(B, T, H, head_dim)
        Q = Q_projection.transpose(1, 2)

        multi_K_projection = self.multi_Khead_projected(x)
        K_projection = multi_K_projection.reshape(B, T, H, head_dim)
        K = K_projection.transpose(1, 2)

        multi_V_projection = self.multi_Vhead_projected(x)
        V_projection = multi_V_projection.reshape(B, T, H, head_dim)
        V = V_projection.transpose(1, 2)

        S = Q @ K.transpose(2, 3) / math.sqrt(head_dim)
        # S = Q @ K.transpose(2, 3)
        allowed = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()

        S = S.masked_fill(~allowed, float('-inf'))

        A = F.softmax(S, dim=-1)
        multi_head_attention = A @ V
        attention = multi_head_attention.transpose(1, 2).reshape(B, T, D)
        attention_projection = self.attention_projected(attention)

        U1 = self.norm1(x + attention_projection)
        C, A = self.model(U1, memory)
        U2 = self.norm2(U1 + C)
        Y = self.norm3(U2 + self.FFN(U2))

        return Y
