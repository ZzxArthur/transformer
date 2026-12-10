# 本页总结：实现双向 EncoderBlock：各源位置可读取全部有效源位置，并屏蔽 PAD key。
# 多头自注意力后接残差、LayerNorm 和前馈网络，输出供后续编码层使用的隐藏表示。

import torch.nn as nn
import importlib

masked_attention = importlib.import_module("09_padding_and_loss").masked_attention


class EncoderBlock(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()

        self.multi_Qhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_Khead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_Vhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.FFN = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.ReLU(),
            nn.Linear(4*d_model, d_model)
        )

        self.attention_projected = nn.Linear(in_features=d_model, out_features=d_model)

    def forward(self, x, sourse_valid=None):
        B, T, D = x.shape
        num_head = 2
        head_dim = D // num_head #张量一定要是整数 所以要用 // 而不是 /

        multi_Qhead_projection = self.multi_Qhead_projected(x)
        single_Qhead_projection = multi_Qhead_projection.reshape(B, T, num_head, head_dim)
        Qhead_projection = single_Qhead_projection.transpose(1, 2)

        multi_Khead_projection = self.multi_Khead_projected(x)
        single_Khead_projection = multi_Khead_projection.reshape(B, T, num_head, head_dim)
        Khead_projection = single_Khead_projection.transpose(1, 2)

        multi_Vhead_projection = self.multi_Vhead_projected(x)
        single_Vhead_projection = multi_Vhead_projection.reshape(B, T, num_head, head_dim)
        Vhead_projection = single_Vhead_projection.transpose(1, 2)

        C, A = masked_attention(
            Qhead_projection,
            Khead_projection,
            Vhead_projection,
            valid=sourse_valid
            )

        multi_attention = C.transpose(1, 2).reshape(B, T, D)
        attention_projection = self.attention_projected(multi_attention)

        U1 = self.norm1(x + attention_projection)
        U2 = self.FFN(U1) + U1
        Y = self.norm2(U2)
        return Y




