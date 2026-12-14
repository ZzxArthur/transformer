# 本页总结：在生成前分别计算两层 Cross-Attention 的固定源 K、V，
# 当前查询只投影 Q 后读取缓存；已接入两层逐词生成，完整结果与缓存复用已通过教师检查。

import importlib
import math
import torch

m15 = importlib.import_module("15_decoder_kv_cache")
model = m15.model
decoder_token_to_id = m15.decoder_token_to_id

masked_attention = importlib.import_module(
    "09_padding_and_loss"
).masked_attention

source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
BOS_ID = decoder_token_to_id["<BOS>"]
EOS_ID = decoder_token_to_id["<EOS>"]
output_ids = torch.tensor([[BOS_ID]], dtype=torch.long)

model.eval()
max_len = 7

def cross_kv_cache(cross_layer, U1, source_valid, cross_cache):
    B, T, D = U1.shape
    H = 2
    head_dim = D // H
    Q_cross = cross_layer.multi_crossQhead_projected(U1)
    Q_cross = Q_cross.reshape(B, T, H, head_dim).transpose(1, 2)
    K_cross, V_cross = cross_cache
    C, A = masked_attention(Q_cross, K_cross, V_cross, valid=source_valid)
    attention = C.transpose(1, 2).reshape(B, T, D)
    attention_projection = cross_layer.attention_projected(attention)
    return attention_projection, A


def decoder_kv_cache(block, decoder_new_x, source_valid,
                     decoder_kvcache, cross_kvcache):
    B, T, D = decoder_new_x.shape  # 本次 T=1
    H = 2
    head_dim = D // H

    Q_new = block.multi_Qhead_projected(decoder_new_x)
    Q_new = Q_new.reshape(B, T, H, head_dim).transpose(1, 2)

    K_new = block.multi_Khead_projected(decoder_new_x)
    K_new = K_new.reshape(B, T, H, head_dim).transpose(1, 2)

    V_new = block.multi_Vhead_projected(decoder_new_x)
    V_new = V_new.reshape(B, T, H, head_dim).transpose(1, 2)

    if decoder_kvcache is None:
        # 第一次 没有历史
        K_cache = K_new
        V_cache = V_new
    else:
        K_past, V_past = decoder_kvcache

        # dim=2 是拆头之后的序列维度
        K_cache = torch.cat([K_past, K_new], dim=2)
        V_cache = torch.cat([V_past, V_new], dim=2)
    decoder_kvcache = (K_cache, V_cache)

    S = Q_new @ K_cache.transpose(-2, -1) / math.sqrt(head_dim)
    A = torch.nn.functional.softmax(S, dim=-1)
    C = A @ V_cache

    attention = C.transpose(1, 2).reshape(B, T, D)
    attention_projection = block.attention_projected(attention)

    U1 = block.norm1(decoder_new_x + attention_projection)
    C, A = cross_kv_cache(block.model, U1, source_valid, cross_kvcache)

    U2 = block.norm2(U1 + C)
    Y = block.norm3(U2 + block.FFN(U2))
    return Y, decoder_kvcache


cross_caches = [None for _ in model.decoder_blocks]
decoder_caches = [None for _ in model.decoder_blocks]
with torch.no_grad():
    memory, source_valid = model.encoder(source_ids)
    for i, decoder_block in enumerate(model.decoder_blocks):
        cross_layer = decoder_block.model
        B, T, D = memory.shape
        H = 2
        head_dim = D // H

        multi_crossKhead_projection = cross_layer.multi_crossKhead_projected(memory)
        multi_crossVhead_projection = cross_layer.multi_crossVhead_projected(memory)

        K_cross = multi_crossKhead_projection.reshape(B, T, H, head_dim).transpose(1, 2)
        V_cross = multi_crossVhead_projection.reshape(B, T, H, head_dim).transpose(1, 2)
        cross_caches[i] = (K_cross, V_cross)

    while output_ids[:, -1].item() != EOS_ID and output_ids.shape[1] < max_len:
        current_ids = output_ids[:, -1:]
        position = output_ids.shape[1] - 1
        decoder_x = (model.decoder_embedding(current_ids) +
                     model.decoder_position_embedding(torch.tensor([position], device=output_ids.device)))

        for i, block in enumerate(model.decoder_blocks):
            new_y, kv_cache = decoder_kv_cache(
                block,
                decoder_x,
                source_valid,
                decoder_caches[i],
                cross_caches[i]
            )
            decoder_x = new_y          # 当前层输出，成为下一层输入
            decoder_caches[i] = kv_cache # 保存当前层更新后的缓存
        logits = model.target_vocab_projected(new_y)
        next_token_logits = logits[:, -1, :]
        next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        output_ids = torch.cat([output_ids, next_token_ids], dim=1)
    id_to_token = {idx: token for token, idx in decoder_token_to_id.items()}
    print([id_to_token[idx] for idx in output_ids[0].tolist()])
    