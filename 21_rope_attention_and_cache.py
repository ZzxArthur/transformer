import math
import importlib
import torch
import torch.nn as nn

apply_rope = importlib.import_module("20_rope").apply_rope

torch.manual_seed(42)
x = torch.randn(1, 4, 16)
positions = torch.arange(4, dtype=torch.long)
B, T, D = x.shape
H = 2
head_dim = D // H

q_projected = torch.nn.Linear(D, D, bias=False)
k_projected = torch.nn.Linear(D, D, bias=False)
v_projected = torch.nn.Linear(D, D, bias=False)

mutil_Q = q_projected(x)
Q = mutil_Q.reshape(B, T, H, head_dim).transpose(1, 2)
mutil_K = k_projected(x)
K = mutil_K.reshape(B, T, H, head_dim).transpose(1, 2)
mutil_V = v_projected(x)
V = mutil_V.reshape(B, T, H, head_dim).transpose(1, 2)

Q = apply_rope(Q, positions)
K = apply_rope(K, positions)

allowed = torch.ones(T, T, dtype=bool).tril()
print(allowed)
S = Q @ K.transpose(2, 3) / math.sqrt(head_dim)
S = S.masked_fill(~allowed, float('-inf'))
A = torch.nn.functional.softmax(S, dim=-1)
C = A @ V
attention = C.transpose(1, 2).reshape(B, T, D)
print(attention)

kv_cache = None
step_outputs = []
for t in range(4):
    x_new = x[:, t:t+1, :]
    position_new = positions[t:t+1]
    mutil_Q = q_projected(x_new)
    Q = mutil_Q.reshape(B, 1, H, head_dim).transpose(1, 2)
    mutil_K = k_projected(x_new)
    K_new = mutil_K.reshape(B, 1, H, head_dim).transpose(1, 2)
    mutil_V = v_projected(x_new)
    V_new = mutil_V.reshape(B, 1, H, head_dim).transpose(1, 2)

    Q = apply_rope(Q, position_new)
    K_new = apply_rope(K_new, position_new)

    if kv_cache is None:
        K_cache = K_new
        V_cache = V_new
    else:
        K_past, V_past = kv_cache
        K_cache = torch.cat([K_past, K_new], dim=2)
        V_cache = torch.cat([V_past, V_new], dim=2)
    kv_cache = (K_cache, V_cache)

    S = Q @ K_cache.transpose(-2, -1) / math.sqrt(head_dim)
    A = torch.nn.functional.softmax(S, dim=-1)
    C = A @ V_cache
    step_output = C.transpose(1, 2).reshape(B, 1, D)
    step_outputs.append(step_output)

cached_output = torch.cat(step_outputs, dim=1)

print((attention - cached_output).abs().max())
print(torch.allclose(attention, cached_output, atol=1e-5))

