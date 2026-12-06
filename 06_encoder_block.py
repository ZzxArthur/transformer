import math
import torch
import torch.nn as nn
import importlib


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()

        self.multi_Qhead_projected = nn.Linear(in_features=16, out_features=16, bias=False)
        self.multi_Khead_projected = nn.Linear(in_features=16, out_features=16, bias=False)
        self.multi_Vhead_projected = nn.Linear(in_features=16, out_features=16, bias=False)

        self.norm1 = nn.LayerNorm(16)
        self.norm2 = nn.LayerNorm(16)

        self.FFN = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 16)
        )

        self.attention_projected = nn.Linear(in_features=16, out_features=16)

    def forward(self, x):
        C, T, H = x.shape
        num_head = 2
        head_dim = H // num_head #张量一定要是整数 所以要用 // 而不是 /

        multi_Qhead_projection = self.multi_Qhead_projected(x)
        single_Qhead_projection = multi_Qhead_projection.reshape(C, T, num_head, head_dim)
        single_Qhead_projection = single_Qhead_projection.transpose(1, 2)

        multi_Khead_projection = self.multi_Khead_projected(x)
        single_Khead_projection = multi_Khead_projection.reshape(C, T, num_head, head_dim)
        single_Khead_projection = single_Khead_projection.transpose(1, 2)

        multi_Vhead_projection = self.multi_Vhead_projected(x)
        single_Vhead_projection = multi_Vhead_projection.reshape(C, T, num_head, head_dim)
        single_Vhead_projection = single_Vhead_projection.transpose(1, 2)

        S = single_Qhead_projection @ single_Khead_projection.transpose(2, 3) / math.sqrt(head_dim)

        A = nn.functional.softmax(S, dim=-1)

        single_attention = A @ single_Vhead_projection # [B,H,T,8]
        multi_attention = single_attention.transpose(1, 2).reshape(C, T, 16)

        attention_projection = self.attention_projected(multi_attention)

        U1 = self.norm1(x + attention_projection)
        U2 = self.FFN(U1) + U1
        Y = self.norm2(U2)
        return Y




