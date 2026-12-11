# 本页总结：为两层 Decoder 分别保存自注意力 KV Cache，只输入最新 token 和真实位置编号，
# 逐层传递隐藏向量并生成下一个词；中文源句仅编码一次，当前实现已通过教师数值对照。

import importlib
import torch

m15 = importlib.import_module("15_decoder_kv_cache")
model = m15.model
decoder_kv_cache = m15.decoder_kv_cache
decoder_token_to_id = m15.decoder_token_to_id

source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
BOS_ID = decoder_token_to_id["<BOS>"]
EOS_ID = decoder_token_to_id["<EOS>"]
output_ids = torch.tensor([[BOS_ID]], dtype=torch.long)

model.eval()
max_len = 7
with torch.no_grad():
    memory, source_valid = model.encoder(source_ids)
    layer_caches = [None for _ in model.decoder_blocks]
    while output_ids[:, -1] != EOS_ID and output_ids.shape[1] < max_len:
        current_ids = output_ids[:, -1:]  # [1,1] 每次嵌入只用最新的token, 并使用他的真实位置
        position = output_ids.shape[1] - 1

        decoder_x = (
            model.decoder_embedding(current_ids)
            + model.decoder_position_embedding(
                torch.tensor([position], device=output_ids.device)
            )
        )

        for i, block in enumerate(model.decoder_blocks):
            decoder_new_x = decoder_x
            new_y, kv_cache = decoder_kv_cache(
                block,
                decoder_new_x,
                memory,
                source_valid,
                layer_caches[i],
            )
            decoder_x = new_y          # 当前层输出，成为下一层输入
            layer_caches[i] = kv_cache # 保存当前层更新后的缓存

        logits = model.target_vocab_projected(new_y)
        next_token_logits = logits[:, -1, :]
        next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        output_ids = torch.cat([output_ids, next_token_ids], dim=1)
