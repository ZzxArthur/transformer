# 本页总结：比较完整模型调用与手动分开调用 Encoder、Decoder 得到的 logits，
# 再对照两种逐词生成路径：每步执行完整模型，以及仅编码一次并持续复用同一份 memory。

import importlib
import torch

m12 = importlib.import_module("12_compositional_data_and_diagnosis")
model = m12.model
input_token_to_id = m12.input_token_to_id
output_token_to_id = m12.output_token_to_id
BOS_ID = m12.BOS_ID
EOS_ID = m12.EOS_ID

# 1. Encode the source "你爱机器人" into a long tensor [1, 5].
source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
prefix_ids = torch.tensor([[BOS_ID]], dtype=torch.long)
# 2. Use model.eval()
model.eval()

# 3. For the fixed prefix ["<BOS>", "you"], compare:
#    model(source_ids, prefix_ids)
#    model.decode(prefix_ids, memory, source_valid)
# 单独建立固定前缀，避免使用上面循环生成后的 prefix_ids
fixed_prefix_ids = torch.tensor(
    [[BOS_ID, output_token_to_id["you"]]],
    dtype=torch.long,
)

with torch.no_grad():
    # 方式一：交给整个模型计算
    logits_full = model(source_ids, fixed_prefix_ids)

    # 方式二：自己分两步计算
    memory, source_valid = model.encoder(source_ids)
    logits_split = model.decoder(
        fixed_prefix_ids, memory, source_valid
    )

print(logits_full.shape)   # [1, 2, 9]
print(logits_split.shape)  # [1, 2, 9]

difference = (logits_full - logits_split).abs().max()
print("两种方式的最大分数差：", difference.item())
# 4. Generate with the original full-model call inside the loop.
with torch.no_grad():
    while prefix_ids[0, -1].item() != EOS_ID and prefix_ids.shape[1] < 7:
        logits = model(source_ids, prefix_ids)
        next_token_logits = logits[:, -1, :] # 只取最后一个时间步
        next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True) #keepdim 防止裁剪
        prefix_ids = torch.cat([prefix_ids, next_token_ids], dim=1)
    print(prefix_ids)
# 5. Generate again: call encode once BEFORE the loop,
#    then call decode with the growing prefix INSIDE the loop.
prefix_ids = torch.tensor([[BOS_ID]], dtype=torch.long)
with torch.no_grad():
    memory, source_valid = model.encoder(source_ids)
    while prefix_ids[0, -1].item() != EOS_ID and prefix_ids.shape[1] < 7:
        logits = model.decoder(prefix_ids, memory, source_valid)
        next_token_logits = logits[:, -1, :] # 只取最后一个时间步
        next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True) #keepdim 防止裁剪
        prefix_ids = torch.cat([prefix_ids, next_token_ids], dim=1)
    print(prefix_ids)
# 6. Stop at EOS or a total target length of 7.

# 7. Print both generated sequences and compare them.