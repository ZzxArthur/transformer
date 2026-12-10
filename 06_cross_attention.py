# 本页总结：实现多头 Cross-Attention：Q 来自 Decoder 隐藏表示，K、V 来自 Encoder memory。
# 支持屏蔽源 PAD 位置，返回合头投影后的输出和各头的注意力权重矩阵。

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import importlib

masked_attention = importlib.import_module("09_padding_and_loss").masked_attention


class CrossAttention(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()

        self.multi_crossQhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_crossKhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_crossVhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.attention_projected = nn.Linear(in_features=d_model, out_features=d_model)

    def forward(self, decoder_hidden, memory, source_valid=None):
        B, T, D = decoder_hidden.shape
        T1 = memory.shape[1]
        H = 2
        head_dim = D // H

        multi_crossQhead_projection = self.multi_crossQhead_projected(decoder_hidden)
        single_crossQhead_projection = multi_crossQhead_projection.reshape(B, T, H, head_dim)
        crossQhead_projection = single_crossQhead_projection.transpose(1, 2)

        multi_crossKhead_projection = self.multi_crossKhead_projected(memory)
        single_crossKhead_projection = multi_crossKhead_projection.reshape(B, T1, H, head_dim)
        crossKhead_projection = single_crossKhead_projection.transpose(1, 2)

        multi_crossVhead_projection = self.multi_crossVhead_projected(memory)
        single_crossVhead_projection = multi_crossVhead_projection.reshape(B, T1, H, head_dim)
        crossVhead_projection = single_crossVhead_projection.transpose(1, 2)

        C, A = masked_attention(
            crossQhead_projection,
            crossKhead_projection,
            crossVhead_projection,
            valid=source_valid
            )

        attention = C.transpose(1, 2).reshape(B, T, D)
        attention_projection = self.attention_projected(attention)
        return attention_projection, A


if __name__ == "__main__":
    torch.manual_seed(42)

    model = CrossAttention()

    decoder_hidden = torch.randn(2, 3, 16)
    memory = torch.randn(2, 5, 16)

    C, A = model(decoder_hidden, memory)
    print(C.shape, A.shape)
    print(A[0, 0])               # 一头的 [3,5] 权重
    print(A[0, 0].sum(dim=-1))   # 应接近 [1,1,1]
