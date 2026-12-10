# 本页总结：训练小型语言模型学习两句中文的下一个 token 预测，并逐 token 贪心续写。
# 当前从“爱”开始生成，用于观察训练时没有覆盖该起始前缀时的续写表现。

import torch
import importlib

import torch.nn.functional as F

model_module = importlib.import_module("04_transformer_model")
TinyTransformerLM = model_module.TinyTransformerLM

torch.manual_seed(42)

texts = ["我爱机器人", "你爱机器人"]

token_to_id = {
    "我": 0,
    "爱": 1,
    "机": 2,
    "器": 3,
    "人": 4,
    "你": 5,
}
batch_ids = []
for text in texts:
    tokens = list(text)
    token_id = [token_to_id[token] for token in tokens]
    batch_ids.append(token_id)

all_ids = torch.tensor(batch_ids, dtype=torch.long)
input_ids = all_ids[:, :-1]
target_ids = all_ids[:, 1:]

model = TinyTransformerLM(vocab_size=len(token_to_id))
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
# Train the model for 300 updates and report periodic losses.
for step in range(300):
    logits = model(input_ids)
    logits_flatten = logits.reshape(-1, 6)
    target_ids_flatten = target_ids.reshape(-1)

    optimizer.zero_grad()
    loss = F.cross_entropy(logits_flatten, target_ids_flatten)
    loss.backward()
    with torch.no_grad():
        optimizer.step()

    if step % 50 == 0:
        print(loss)

# Start from the two prompt tokens.
model.eval()
eval_text = [texts[0][1], texts[1][1]]
print("eval_text", eval_text)
batch_ids = []
for text in eval_text:
    tokens = list(text)
    token_id = [token_to_id[token] for token in tokens]
    batch_ids.append(token_id)

prefix_ids = torch.tensor(batch_ids, dtype=torch.long)
print(prefix_ids.shape)
with torch.no_grad():
    for _ in range(4):
        logits = model(prefix_ids)
        last_scores = logits[:, -1, :]
        next_ids = last_scores.argmax(dim=-1, keepdim=True)  # [B,1]
        prefix_ids = torch.cat((prefix_ids, next_ids), dim=1)

id_to_token = {idx: token for token, idx in token_to_id.items()} # 反转

generated_texts = []
for ids in prefix_ids.tolist():
    tokens = [id_to_token[idx] for idx in ids]
    generated_texts.append(tokens)
print(generated_texts)
