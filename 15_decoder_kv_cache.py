# 本页总结：目标：为单个 DecoderBlock 实现自注意力 KV Cache，每步只处理一个新 token，
# 复用历史 K、V，并将四次增量输出与同一层的整段计算结果进行数值对照。
# 当前状态：已实现单层增量计算；教师临时检查通过，脚本尚未加入完整输出对照。

import importlib
import torch
import math

from pathlib import Path

# 1. 读取检查点
checkpoint = torch.load(
    Path(__file__).with_name("12.pt"),
    map_location="cpu",
    weights_only=True,
)

encoder_token_to_id = checkpoint["encoder_token_to_id"]
decoder_token_to_id = checkpoint["decoder_token_to_id"]

# 2. 导入模型类，创建与训练时相同的结构
TinyTransformerSeq2Seq = importlib.import_module(
    "07_encoder_decoder_model"
).TinyTransformerSeq2Seq

model = TinyTransformerSeq2Seq(
    d_model=16,
    vocab_size=len(decoder_token_to_id),
    PAD_ID=encoder_token_to_id["<PAD>"],
    max_len=10,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

block = model.decoder_blocks[0]

source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
target_ids = torch.tensor([[0, 2, 3, 5]], dtype=torch.long)


# 沿序列维追加 K、V，各层分别保存缓存。


def decoder_kv_cache(block, decoder_new_x, memory, source_valid, kv_cache):
    B, T, D = decoder_new_x.shape  # 本次 T=1
    H = 2
    head_dim = D // H

    Q_new = block.multi_Qhead_projected(decoder_new_x)
    Q_new = Q_new.reshape(B, T, H, head_dim).transpose(1, 2)

    K_new = block.multi_Khead_projected(decoder_new_x)
    K_new = K_new.reshape(B, T, H, head_dim).transpose(1, 2)

    V_new = block.multi_Vhead_projected(decoder_new_x)
    V_new = V_new.reshape(B, T, H, head_dim).transpose(1, 2)

    if kv_cache is None:
        # 第一次 没有历史
        K_cache = K_new
        V_cache = V_new
    else:
        K_past, V_past = kv_cache

        # dim=2 是拆头之后的序列维度
        K_cache = torch.cat([K_past, K_new], dim=2)
        V_cache = torch.cat([V_past, V_new], dim=2)
    kv_cache = (K_cache, V_cache)

    S = Q_new @ K_cache.transpose(-2, -1) / math.sqrt(head_dim)
    A = torch.nn.functional.softmax(S, dim=-1)
    C = A @ V_cache

    attention = C.transpose(1, 2).reshape(B, T, D)
    attention_projection = block.attention_projected(attention)

    U1 = block.norm1(decoder_new_x + attention_projection)
    C, A = block.model(U1, memory, source_valid)

    U2 = block.norm2(U1 + C)
    Y = block.norm3(U2 + block.FFN(U2))
    return Y, kv_cache


with torch.no_grad():
    memory, source_valid = model.encoder(source_ids)
    decoder_x = model.decoder_embedding(target_ids) + \
        model.decoder_position_embedding(torch.arange(target_ids.shape[1], device=target_ids.device))
    kv_cache = None               # 第一步，还没有历史
    for t in range(target_ids.shape[1]):
        decoder_new_x = decoder_x[:, t:t+1, :]
        new_y, kv_cache = decoder_kv_cache(
            block,
            decoder_new_x,
            memory,
            source_valid,
            kv_cache,
        )

