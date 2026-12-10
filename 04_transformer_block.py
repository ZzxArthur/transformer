# 本页总结：按计算顺序搭建一个 Transformer Block：多头因果注意力之后，
# 接入两次残差连接、LayerNorm 和前馈网络，最后通过词表层计算预测损失。

import math
import torch
from torch import nn
from torch.nn import functional as F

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
position_ids = torch.arange(4, dtype=torch.long)

token_embedding = nn.Embedding(num_embeddings=len(token_to_id), embedding_dim=16)
position_embedding = nn.Embedding(num_embeddings=input_ids.shape[1], embedding_dim=16)

x = token_embedding(input_ids) + position_embedding(position_ids)

muti_Qhead_projected = nn.Linear(in_features=16, out_features=16, bias=False)
muti_Khead_projected = nn.Linear(in_features=16, out_features=16, bias=False)
muti_Vhead_projected = nn.Linear(in_features=16, out_features=16, bias=False)

B, T, D = x.shape
H = 2
head_dim = D // H

muti_Q_projection = muti_Qhead_projected(x)
Q_projection = muti_Q_projection.reshape(B, T, H, head_dim)
Q = Q_projection.transpose(1, 2)

muti_K_projection = muti_Khead_projected(x)
K_projection = muti_K_projection.reshape(B, T, H, head_dim)
K = K_projection.transpose(1, 2)

muti_V_projection = muti_Vhead_projected(x)
V_projection = muti_V_projection.reshape(B, T, H, head_dim)
V = V_projection.transpose(1, 2)

S = Q @ K.transpose(2, 3) / math.sqrt(head_dim)
allowed = torch.ones(
    T, T,
    dtype=bool
).tril()
S = S.masked_fill(~allowed, float('-inf'))


attention = nn.functional.softmax(S, dim=-1) @ V # [B,H,T,8]
print(attention.shape)
merge_attention = attention.transpose(1, 2)
muti_attension_head = merge_attention.reshape(B, T, D)

attension_projected = nn.Linear(in_features=D, out_features=16)

attension_projection = attension_projected(muti_attension_head)

# Add the attention residual and apply the first layer normalization.
norm1 = nn.LayerNorm(16)
norm2 = nn.LayerNorm(16)
FFN = nn.Sequential(
    nn.Linear(16, 64),
    nn.ReLU(),

    nn.Linear(64, 16)
)

U1 = norm1(attension_projection + x)
U2 = FFN(U1) + U1
Y = norm2(U2)

logits_projection = nn.Linear(16, len(token_to_id))
logits = logits_projection(Y)

logits_flat = logits.reshape(-1, 6)  # [8,6]
targets_flat = target_ids.reshape(-1)  # [8]
loss = F.cross_entropy(logits_flat, targets_flat)

print(loss)