# 本页总结：将因果注意力、残差、LayerNorm 和前馈网络封装为 TransformerBlock，
# 再堆叠两层组成 TinyTransformerLM；直接运行本文件会演示一次 SGD 参数更新。

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(self, d_model=16):
        super().__init__()

        self.multi_Qhead_projected = nn.Linear(d_model, d_model, bias=False)
        self.multi_Khead_projected = nn.Linear(d_model, d_model, bias=False)
        self.multi_Vhead_projected = nn.Linear(d_model, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.FFN = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),

            nn.Linear(4 * d_model, d_model)
        )

        self.attention_projected = nn.Linear(d_model, d_model)

    def forward(self, x):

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
        U2 = self.FFN(U1) + U1
        Y = self.norm2(U2)
        return Y


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=16):
        super().__init__()

        self.vocab_size = vocab_size

        self.input_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(4, d_model)
        self.logits_projected = nn.Linear(d_model, vocab_size)

        self.blocks = nn.Sequential(
            TransformerBlock(d_model),
            TransformerBlock(d_model),
        )

    def forward(self, input_ids):
        T = input_ids.shape[1]
        position_ids = torch.arange(T, dtype=torch.long)
        x = self.input_embedding(input_ids) + self.position_embedding(position_ids)

        Y = self.blocks(x)
        logits = self.logits_projected(Y)

        return logits


if __name__ == "__main__":
    torch.manual_seed(42)

    texts = ["我爱机器人", "你爱机器人"]

    token_to_id = {
        "我": 0,
        "爱": 1,
        "机": 2,
        "器": 3,
        "人": 4,
        "你": 5,
    }
    batch_ids = []
    for text in texts:
        tokens = list(text)
        token_id = [token_to_id[token] for token in tokens]
        batch_ids.append(token_id)

    all_ids = torch.tensor(batch_ids, dtype=torch.long)
    input_ids = all_ids[:, :-1]
    target_ids = all_ids[:, 1:]

    model = TinyTransformerLM(vocab_size=len(token_to_id))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    logits = model(input_ids)
    logits_flatten = logits.reshape(-1, 6)
    target_ids_flatten = target_ids.reshape(-1)

    optimizer.zero_grad()
    loss_before = F.cross_entropy(logits_flatten, target_ids_flatten)
    loss_before.backward()
    with torch.no_grad():
        optimizer.step()

    logits = model(input_ids)
    print(input_ids.shape)
    logits_flatten = logits.reshape(-1, 6)
    target_ids_flatten = target_ids.reshape(-1)

    loss_after = F.cross_entropy(logits_flatten, target_ids_flatten)

    print(loss_before, loss_after)
