import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()

        self.multi_crossQhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_crossKhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.multi_crossVhead_projected = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.attention_projected = nn.Linear(in_features=d_model, out_features=d_model)

    def forward(self, decoder_hidden, memory):
        B, T, D = decoder_hidden.shape
        T1 = memory.shape[1]
        H = 2
        head_dim = D // H

        multi_crossQhead_projection = self.multi_crossQhead_projected(decoder_hidden)
        single_crossQhead_projection = multi_crossQhead_projection.reshape(B, T, H, head_dim)
        single_crossQhead_projection = single_crossQhead_projection.transpose(1, 2)

        multi_crossKhead_projection = self.multi_crossKhead_projected(memory)
        single_crossKhead_projection = multi_crossKhead_projection.reshape(B, T1, H, head_dim)
        single_crossKhead_projection = single_crossKhead_projection.transpose(1, 2)

        multi_crossVhead_projection = self.multi_crossVhead_projected(memory)
        single_crossVhead_projection = multi_crossVhead_projection.reshape(B, T1, H, head_dim)
        single_crossVhead_projection = single_crossVhead_projection.transpose(1, 2)

        S = single_crossQhead_projection @ single_crossKhead_projection.transpose(2, 3) / math.sqrt(head_dim)
        A = F.softmax(S, dim=-1)
        C = A @ single_crossVhead_projection
        C = C.transpose(1, 2).reshape(B, T, D)
        C = self.attention_projected(C)
        return C, A


if __name__ == "__main__":
    torch.manual_seed(42)

    model = CrossAttention()

    decoder_hidden = torch.randn(2, 3, 16)
    memory = torch.randn(2, 5, 16)

    C, A = model(decoder_hidden, memory)
    print(C.shape, A.shape)
    print(A[0, 0])               # 一头的 [3,5] 权重
    print(A[0, 0].sum(dim=-1))   # 应接近 [1,1,1]