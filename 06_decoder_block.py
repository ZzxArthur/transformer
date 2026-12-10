# 本页总结：实现完整 DecoderBlock：依次执行因果自注意力、读取 Encoder memory 的
# Cross-Attention、前馈网络，并在三个子层后分别进行残差连接与 LayerNorm。

import math
import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F

CrossAttention = importlib.import_module(
    "06_cross_attention"
).CrossAttention
masked_attention = importlib.import_module("09_padding_and_loss").masked_attention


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

    def forward(self, x, memory, source_valid=None, target_valid=None):
        B, T, D = x.shape
        H = 2
        head_dim = D // H

        multi_Qhead_projection = self.multi_Qhead_projected(x)
        Qhead_projection = multi_Qhead_projection.reshape(B, T, H, head_dim)
        Qhead_projection = Qhead_projection.transpose(1, 2)

        multi_Khead_projection = self.multi_Khead_projected(x)
        Khead_projection = multi_Khead_projection.reshape(B, T, H, head_dim)
        Khead_projection = Khead_projection.transpose(1, 2)

        multi_Vhead_projection = self.multi_Vhead_projected(x)
        Vhead_projection = multi_Vhead_projection.reshape(B, T, H, head_dim)
        Vhead_projection = Vhead_projection.transpose(1, 2)

        C, A = masked_attention(
            Qhead_projection,
            Khead_projection,
            Vhead_projection,
            decoder=True,
            valid=target_valid
            )

        attention = C.transpose(1, 2).reshape(B, T, D)
        attention_projection = self.attention_projected(attention)

        U1 = self.norm1(x + attention_projection)
        C, A = self.model(U1, memory, source_valid)

        U2 = self.norm2(U1 + C)
        Y = self.norm3(U2 + self.FFN(U2))

        return Y
