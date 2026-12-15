# 本页总结：实现完整 DecoderBlock：依次执行因果自注意力、读取 Encoder memory 的
# Cross-Attention、前馈网络，并在三个子层后分别进行残差连接与 LayerNorm。
# forward处理完整目标序列，forward_step处理一个新位置并返回更新后的self KV缓存。

import math
import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F

CrossAttention = importlib.import_module(
    "06_cross_attention"
).CrossAttention
masked_attention = importlib.import_module("09_padding_and_loss").masked_attention
apply_rope = importlib.import_module("20_rope").apply_rope


class DecoderBlock(nn.Module):
    def __init__(self, d_model=16, use_rope=False):
        super().__init__()
        self.use_rope = use_rope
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

    def forward_step(self, x_new, source_valid, self_cache, cross_cache, position_ids):
        B, T, D = x_new.shape  # 本次 T=1
        H = 2
        head_dim = D // H

        Q_new = self.multi_Qhead_projected(x_new)
        Q_new = Q_new.reshape(B, T, H, head_dim).transpose(1, 2)

        K_new = self.multi_Khead_projected(x_new)
        K_new = K_new.reshape(B, T, H, head_dim).transpose(1, 2)

        V_new = self.multi_Vhead_projected(x_new)
        V_new = V_new.reshape(B, T, H, head_dim).transpose(1, 2)

        if self.use_rope:

            Q_new = apply_rope(Q_new, position_ids)
            K_new = apply_rope(K_new, position_ids)

        if self_cache is None:
            # 第一次 没有历史
            K_cache = K_new
            V_cache = V_new
        else:
            K_past, V_past = self_cache

            # dim=2 是拆头之后的序列维度
            K_cache = torch.cat([K_past, K_new], dim=2)
            V_cache = torch.cat([V_past, V_new], dim=2)
        self_cache = (K_cache, V_cache)

        S = Q_new @ K_cache.transpose(-2, -1) / math.sqrt(head_dim)
        A = torch.nn.functional.softmax(S, dim=-1)
        C = A @ V_cache

        attention = C.transpose(1, 2).reshape(B, T, D)
        attention_projection = self.attention_projected(attention)

        U1 = self.norm1(x_new + attention_projection)
        C, A = self.model.cross_kv_cache(U1, cross_cache, source_valid)

        U2 = self.norm2(U1 + C)
        Y_new = self.norm3(U2 + self.FFN(U2))

        return Y_new, self_cache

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

        if self.use_rope:
            position = torch.arange(T)
            Qhead_projection = apply_rope(Qhead_projection, position)
            Khead_projection = apply_rope(Khead_projection, position)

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
