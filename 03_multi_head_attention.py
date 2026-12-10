# 本页总结：显式写出两个独立注意力头，各自计算 Q、K、V 和因果注意力，
# 将两个头的输出拼接、投影，再计算下一个 token 预测的交叉熵损失。

import math
import torch
import torch.nn as nn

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
input_ids = all_ids[:, :-1] # [行切片 , 列切片] -1表示从开头索引到最后一个元素之前
target_ids = all_ids[:, 1:] # [行切片 , 列切片] 1表示从开头第二个开始索引
position_ids = torch.arange(4, dtype=torch.long)

input_embedding = nn.Embedding(num_embeddings=len(token_to_id), embedding_dim=16)
position_embedding = nn.Embedding(num_embeddings=input_ids.shape[1], embedding_dim=16)

x = input_embedding(input_ids) + position_embedding(position_ids)

Q1_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
K1_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
V1_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)

Q2_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
K2_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
V2_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)

Q1, K1, V1 = Q1_projection(x), K1_projection(x), V1_projection(x)
Q2, K2, V2 = Q2_projection(x), K2_projection(x), V2_projection(x)

dk = Q1.shape[-1]
T = Q1.shape[-2]

S1 = (Q1 @ K1.transpose(1, 2)) / math.sqrt(dk)
S2 = (Q2 @ K2.transpose(1, 2)) / math.sqrt(dk)

allowed = torch.ones(
    T, T,
    dtype=bool
).tril()
print(allowed)

S1 = S1.masked_fill(~allowed, float("-inf"))
S2 = S2.masked_fill(~allowed, float("-inf"))

attension1 = nn.functional.softmax(S1, dim=-1) @ V1
attension2 = nn.functional.softmax(S2, dim=-1) @ V2

Y = torch.concat((attension1, attension2), dim=-1)
L = Y.shape[-1]

attension_output_projection = nn.Linear(in_features=L, out_features=16, bias=False)
vocab_projection = nn.Linear(in_features=L, out_features=len(token_to_id))

logits = vocab_projection(attension_output_projection(Y))
print(nn.functional.softmax(logits, dim=-1))

logits = logits.reshape(-1, 6)
target_ids = target_ids.reshape(-1)

loss = nn.functional.cross_entropy(logits, target_ids)
print(loss)
