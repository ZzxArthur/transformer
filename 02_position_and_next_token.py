# 本页总结：在单头因果注意力中加入可学习的位置向量和词表输出层，
# 将完整句子错位成输入与目标，计算下一个 token 预测的 logits 和交叉熵损失。

import math
import torch
import torch.nn as nn

torch.manual_seed(42)
# Encode complete sequences and shift inputs and targets.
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
input_ids = all_ids[:, : -1] # 每行取前四个
target_ids = all_ids[:, 1:] # 每行取后四个
positions_ids = torch.arange(4, dtype=torch.long)

input_embedding = nn.Embedding(num_embeddings=len(token_to_id), embedding_dim=16)
position_embedding = nn.Embedding(num_embeddings=input_ids.shape[1], embedding_dim=16)

position_vectors = position_embedding(positions_ids)
x = math.sqrt(16) * input_embedding(input_ids) + position_vectors

Q_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
K_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)
V_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False
)

Q = Q_projection(x)
K = K_projection(x)
V = V_projection(x)

dk = Q.shape[-1]
T = Q.shape[-2]

S = (Q @ K.transpose(1, 2)) / math.sqrt(dk)

allowed = torch.ones(
    T, T,
    dtype=bool
).tril()

S = S.masked_fill(~allowed, float("-inf"))

attension = nn.functional.softmax(S, dim=-1) @ V

output_projection = nn.Linear(in_features=8, out_features=6)

logits = output_projection(attension)

logits = logits.reshape(-1, 6)
target_ids = target_ids.reshape(-1)

print(nn.functional.softmax(logits, dim=-1))
loss = nn.functional.cross_entropy(logits, target_ids)

print(loss)


