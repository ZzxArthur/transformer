# 本页总结：通过 forward hook 提取两层 Decoder 的 Cross-Attention 权重，观察层、头、目标位置和源位置。
# 读取主案例的注意力矩阵及每行最大权重对应的源 token，再用短句加 PAD 检查屏蔽效果，
# 最后移除全部 hook；这里的注意力权重表示源信息的读取分配，不是最终输出词的概率。

import importlib
import torch

m12 = importlib.import_module("12_compositional_data_and_diagnosis")

model = m12.model
encoder_token_to_id = m12.input_token_to_id
decoder_token_to_id = m12.output_token_to_id

BOS_ID = m12.BOS_ID
EOS_ID = m12.EOS_ID
PAD_ID = m12.PAD_ID

# 1. Encode source "你爱机器人" and target prefix
#    ["<BOS>", "you", "love", "robots"] with the module-12 vocabularies.

encoder_texts = ["你爱机器人"]
decoder_texts = ["you love robots"]

encoder_ids = []
decoder_ids = []

for encoder_text, decoder_text in zip(encoder_texts, decoder_texts):
    encoder_tokens = list(encoder_text)
    decoder_tokens = ["<BOS>"] + decoder_text.split() + ["<EOS>"]

    encoder_token_id = [encoder_token_to_id[ids] for ids in encoder_tokens]
    decoder_token_id = [decoder_token_to_id[ids] for ids in decoder_tokens]

    encoder_ids.append(encoder_token_id)
    decoder_ids.append(decoder_token_id)

max_encoder_id_len = max(len(encoder_id) for encoder_id in encoder_ids)
max_decoder_id_len = max(len(dncoder_id) for dncoder_id in decoder_ids)

encoder_padding_ids = [
    seq + [PAD_ID] * (max_encoder_id_len - len(seq))
    for seq in encoder_ids
]
decoder_padding_ids = [
    seq + [PAD_ID] * (max_decoder_id_len - len(seq))
    for seq in decoder_ids
]

encoder_ids = torch.tensor(encoder_padding_ids, dtype=torch.long)
decoder_ids = torch.tensor(decoder_padding_ids, dtype=torch.long)

decoder_input_ids = decoder_ids[:, :-1]
label_ids = decoder_ids[:, 1:]

# 2. Register one forward hook on each block.model in model.decoder_blocks.
#    Append output[1].detach() to a shared list.
#    Keep every hook handle. The callback must return None.
saves = []
handles = []
for block in model.decoder_blocks:
    cross_layer = block.model
    handle = cross_layer.register_forward_hook(
        lambda module, args, ouput: saves.append(ouput[1].detach())
        ) # register_forward_hook() ()里面装的是函数
    handles.append(handle)

# 3. Run one forward pass with model.eval() and torch.no_grad().
model.eval()
with torch.no_grad():
    logits = model(encoder_ids, decoder_input_ids)

# 4. Verify:
#    - Two attention tensors were captured, in decoder-layer order.
#    - Each tensor has shape [1, 2, 4, 5].
#    - Values are finite and nonnegative.
#    - Each row sums approximately to 1.

for save in saves:
    print(save.shape)
    print(save[0][0])
    print(save[0][0][0].sum())

encoder_id_to_token = {id: token for token, id in encoder_token_to_id.items()}
decoder_id_to_token = {id: token for token, id in decoder_token_to_id.items()}
for block_step, save in enumerate(saves):          # 两个block
    for head_step in range(save.shape[1]):        # 每个block两个头
        for row_step, row_weights in enumerate(save[0, head_step]):
            # 每个头四行，每行包含五个源位置的权重
            source_position = row_weights.argmax().item() #这一行哪个位置权重最大？
            source_token_id = encoder_ids[0, source_position].item() #这个源位置存放的 token ID 是多少？
            source_token = encoder_id_to_token[source_token_id] #这个 ID 对应哪个中文字？

# 6. Bonus: clear the captured list, then inspect source
#    ["你", "<PAD>", "<PAD>", "<PAD>", "<PAD>"] with target ["<BOS>"].
#    Verify two tensors of shape [1, 2, 1, 5] and zero PAD-column weights.
saves.clear()

encoder_ids = torch.tensor(
    [[encoder_token_to_id["你"], PAD_ID, PAD_ID, PAD_ID, PAD_ID]],
    dtype=torch.long)
decoder_ids = torch.tensor([[BOS_ID]], dtype=torch.long)

with torch.no_grad():
    logits = model(encoder_ids, decoder_ids)

for block_step, save in enumerate(saves):
    print("block:", block_step, "shape:", save.shape)
    for head_step in range(save.shape[1]):
        print("head:", head_step, "weights:", save[0, head_step, 0])

# 7. Remove every hook handle after all observations are finished.
for handle in handles:
    handle.remove()
