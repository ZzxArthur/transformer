# 本页总结：用合并投影和 reshape、transpose 同时计算多个注意力头，
# 完成拆头、因果注意力、合头、输出投影，以及批量 token 预测的损失计算。

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
texts = ["我爱机器人", "你爱机器人"]

token_to_id = {
    "我": 0,
    "爱": 1,
    "机": 2,
    "器": 3,
    "人": 4,
    "你": 5
}

batch_ids = []
for text in texts:
    tokens = list(text)
    token_id = [token_to_id[token] for token in tokens]
    batch_ids.append(token_id)

all_ids = torch.tensor(batch_ids, dtype=torch.long)
input_ids = all_ids[:, :-1]
target_ids = all_ids[:, 1:]

position_ids = torch.arange(input_ids.shape[1], dtype=torch.long)

input_embedding = nn.Embedding(num_embeddings=len(token_to_id), embedding_dim=16)
position_embedding = nn.Embedding(num_embeddings=input_ids.shape[1], embedding_dim=16)

x = input_embedding(input_ids) + position_embedding(position_ids)

muti_Qhead_projection = nn.Linear(in_features=16, out_features=16, bias=False)
muti_Khead_projection = nn.Linear(in_features=16, out_features=16, bias=False)
muti_Vhead_projection = nn.Linear(in_features=16, out_features=16, bias=False)

B, T, D = x.shape
H = 2
head_dim = D // H

Q_all = muti_Qhead_projection(x)  # [B,T,16]
Q = Q_all.reshape(B, T, H, head_dim)  # [B,T,H,8]
Q = Q.transpose(1, 2)             # [B,H,T,8]
K_all = muti_Khead_projection(x)  # [B,T,16]
K = K_all.reshape(B, T, H, head_dim)  # [B,T,H,8]
K = K.transpose(1, 2)             # [B,H,T,8]
V_all = muti_Vhead_projection(x)  # [B,T,16]
V = V_all.reshape(B, T, H, head_dim)  # [B,T,H,8]
V = V.transpose(1, 2)             # [B,H,T,8]

S = (Q @ K.transpose(2, 3)) / math.sqrt(head_dim)
allowed = torch.ones(
    T, T,
    dtype=bool
).tril()
S = S.masked_fill(~allowed, float("-inf"))

attension = nn.functional.softmax(S, dim=-1) @ V # [B,H,T,8]
merged = attension.transpose(1, 2)  # [B,T,H,8]
merged_attension = merged.reshape(B, T, H * head_dim) # [B,T,16]

attension_projection = nn.Linear(16, 16, bias=False)
logits_projection = nn.Linear(16, len(token_to_id))

output = attension_projection(merged_attension) # [B,T,16]
logits = logits_projection(output)

logits_flat = logits.reshape(-1, 6)  # [8,6]
targets_flat = target_ids.reshape(-1)  # [8]
print(logits_flat)
print(targets_flat)
loss = F.cross_entropy(logits_flat, targets_flat) # 自动softmax求概率

print(loss)

