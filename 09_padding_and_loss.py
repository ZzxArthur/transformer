# 本页总结：实现可选 PAD 屏蔽与因果屏蔽的注意力函数，并演示 Encoder self-attention、
# Decoder self-attention 和 Cross-Attention 的不同屏蔽规则；用 ignore_index 忽略 PAD 标签损失。

import math
import torch
import torch.nn.functional as F


def masked_attention(Q, K, V, valid=None, decoder=False):
    S = Q @ K.transpose(2, 3) / math.sqrt(Q.shape[-1])

    if decoder:
        T = S.shape[3]
        allowed = torch.ones(T, T, dtype=torch.bool).tril()
        S = S.masked_fill(~allowed, float("-inf"))
    if valid is not None:
        valid = valid.unsqueeze(1).unsqueeze(2)
        S = S.masked_fill(~valid, float("-inf"))
    A = F.softmax(S, dim=-1)
    C = A @ V
    return C, A


if __name__ == "__main__":
    torch.manual_seed(42)
    # encoder
    encoder_Q = torch.randn([2, 2, 5, 8], dtype=torch.float32)
    encoder_K = torch.randn([2, 2, 5, 8], dtype=torch.float32)
    encoder_V = torch.randn([2, 2, 5, 8], dtype=torch.float32)
    # decoder
    decoder_Q = torch.randn([2, 2, 4, 8], dtype=torch.float32)
    decoder_K = torch.randn([2, 2, 4, 8], dtype=torch.float32)
    decoder_V = torch.randn([2, 2, 4, 8], dtype=torch.float32)

    encoded_ids = [
        [0, 1, 2, 3, 4],  # 我爱机器人
        [5],              # 你
    ]
    PAD_ID = 6
    max_len = max(len(ids) for ids in encoded_ids) # 得到训练数据中最长一句的长度

    padded_ids = [ids + [PAD_ID] * (max_len - len(ids)) for ids in encoded_ids]
    input_ids = torch.tensor(padded_ids, dtype=torch.long)

    input_valid = input_ids != PAD_ID

    C_encoder, A_encoder = masked_attention(encoder_Q, encoder_K, encoder_V, input_valid)

    print(C_encoder.shape, A_encoder.shape)
    target_ids = torch.tensor([
        [0, 1, 3, 4, 5],
        [0, 2, 5, 6, 6],
    ], dtype=torch.long)

    output_ids = target_ids[:, :-1]
    labels = target_ids[:, 1:]
    output_valid = output_ids != PAD_ID

    C_decoder, A_decoder = masked_attention(decoder_Q, decoder_K, decoder_V, output_valid, decoder=True)

    print(C_decoder.shape, A_decoder.shape)
    C_cross, A_cross = masked_attention(
        decoder_Q,
        encoder_K,
        encoder_V,
        input_valid,    # 源句的有效位置表
        decoder=False,  # 关闭因果遮挡
    )

    print(C_cross.shape, A_cross.shape)

    logits = torch.randn(2, 4, 7)
    position_loss = F.cross_entropy(
        logits.reshape(-1, 7),
        labels.reshape(-1),
        ignore_index=PAD_ID,
        reduction="none",
    )
    print(position_loss)