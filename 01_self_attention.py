# 本页总结：手写单头因果自注意力：将中文字符转为 token ID 和向量，计算 Q、K、V，
# 再通过缩放点积、未来位置屏蔽、softmax 和 V 的加权汇总得到输出。

import math
import torch
from torch import nn

torch.manual_seed(42)
texts = ["我爱机器", "你爱机器"]

token_to_id = {
    "我": 0,
    "爱": 1,
    "机": 2,
    "器": 3,
    "你": 4
}

batch_ids = []
for text in texts:
    tokens = list(text)
    ids = [token_to_id[token] for token in tokens]
    batch_ids.append(ids)

input_ids = torch.tensor(batch_ids, dtype=torch.long)
embedding = nn.Embedding(num_embeddings=len(token_to_id), embedding_dim=16)
x = embedding(input_ids)

print(input_ids)
print(input_ids.shape, input_ids.dtype)
print(embedding.weight.shape)
print(x.shape, x.dtype)
# 创建带有可学习参数的投影层。
Q_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False,
)
K_projection = nn.Linear(
    in_features=16,
    out_features=8,
    bias=False,
)
V_projection = nn.Linear( # 创建带有可学习参数的投影层。
    in_features=16,
    out_features=8,
    bias=False,
)

Q = Q_projection(x)
K = K_projection(x)
V = V_projection(x)

# Compute scaled attention scores.
S = (Q @ K.transpose(1, 2)) / math.sqrt(Q.shape[-1]) # 只交换最后俩轴

# Build the causal visibility mask.
T = Q.shape[-2]
allowed = torch.ones(
    T, T,
    dtype=torch.bool,
    device=Q.device,
).tril()
print(allowed)
# Replace future scores before softmax.意思就是：找到所有不允许读取的位置，把这些位置的分数替换成负无穷。
S = S.masked_fill(~allowed, float("-inf"))

# a = torch.zeros(4, 4)
# for s in S:
#     step_i = 0
#     for i in s:
#         step_j = 0
#         for j in i:
#             if step_j > step_i:
#                 a[step_i, step_j] = torch.tensor(float('-inf'))
#             step_j += 1
#         step_i += 1
# S = S + a

# Normalize and aggregate.
A = nn.functional.softmax(S, dim=-1)
print(A[0])
Z = A @ V
print(Z)
