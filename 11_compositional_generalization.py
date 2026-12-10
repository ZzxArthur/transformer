# 本页总结：用“我”“你”“我爱机器人”三组配对训练，再观察未参与训练的“你爱机器人”。
# 通过训练句与留出组合的生成结果，区分训练样本拟合和未见组合上的泛化表现。

import importlib
import torch
import torch.nn.functional as F

PAD_ID = 6
torch.manual_seed(42)
TinyTransformerSeq2Seq = importlib.import_module(
"07_encoder_decoder_model"
).TinyTransformerSeq2Seq

input_token_to_id = {
    "我": 0,
    "爱": 1,
    "机": 2,
    "器": 3,
    "人": 4,
    "你": 5,
    "<PAD>": PAD_ID
}
output_token_to_id = {
    "<BOS>" : 0,
    "I"     : 1,
    "you"   : 2,
    "love"  : 3,
    "robots": 4,
    "<EOS>" : 5,
    "<PAD>" : PAD_ID
}

train_input_ids = torch.tensor([
    [0, 6, 6, 6, 6],  # 我
    [5, 6, 6, 6, 6],  # 你
    [0, 1, 2, 3, 4],  # 我爱机器人
], dtype=torch.long)

train_target_ids = torch.tensor([
    [0, 1, 5, 6, 6],
    [0, 2, 5, 6, 6],
    [0, 1, 3, 4, 5],
], dtype=torch.long)


output_ids = train_target_ids[:, :-1]
labels = train_target_ids[:, 1:]

model = TinyTransformerSeq2Seq(vocab_size=len(output_token_to_id), PAD_ID=PAD_ID)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(1, 1000+1):
    optimizer.zero_grad()

    logits = model(train_input_ids, output_ids)
    logits_flatten = logits.reshape(-1, 7)
    labels_flatten = labels.reshape(-1)
    loss = F.cross_entropy(logits_flatten, labels_flatten, ignore_index=PAD_ID)
    loss.backward()

    with torch.no_grad():
        optimizer.step()

    if step % 100 == 0:
        print(f"step:{step}, loss:{loss}")

model.eval()

with torch.no_grad():
    final_logits = model(train_input_ids, output_ids)
    final_loss = F.cross_entropy(
        final_logits.reshape(-1, 7), labels.reshape(-1), ignore_index=PAD_ID
    )
print(f"final_loss:{final_loss.item():.8f}")

output_id_to_token = {id: token for token, id in output_token_to_id.items()}
input_id_to_token = {id: token for token, id in input_token_to_id.items()}
eval_input_ids = torch.tensor([
    [0, 6, 6, 6, 6],  # 我
    [5, 6, 6, 6, 6],  # 你
    [0, 1, 2, 3, 4],  # 我爱机器人
    [5, 1, 2, 3, 4],  # 你爱机器人
], dtype=torch.long)
with torch.no_grad():
    for i in range(eval_input_ids.shape[0]):
        source_ids = eval_input_ids[i:i+1]  # [1,5]
        output_ids = torch.tensor([[0]], dtype=torch.long)

        while output_ids[0, -1].item() != 5 and output_ids.shape[1] < 7:
            logits = model(source_ids, output_ids)
            next_token_logits = logits[:, -1, :] # 只取最后一个时间步, shape[1, 7]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            output_ids = torch.cat([output_ids, next_token], dim=1)

        result_tokens = [output_id_to_token[idx.item()] for idx in output_ids[0]]

        input_tokens = [
            input_id_to_token[idx.item()] for idx in source_ids[0]
            if idx.item() != PAD_ID
        ]
        print(input_tokens, result_tokens)
