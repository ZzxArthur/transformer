# 本页总结：从原句的不同起点构造训练片段，累加各片段的梯度后更新模型，扩大前缀覆盖。
# 训练后保存模型参数与词表，并逐一起始字生成续写、统计整段匹配情况。

import torch
import importlib
import torch.nn.functional as F

from pathlib import Path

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
input_batch = []
target_batch = []
for start in range(len(all_ids[0]) - 1):
    input_batch.append(all_ids[:, start:-1])
    target_batch.append(all_ids[:, start + 1:])

model = TinyTransformerLM(vocab_size=len(token_to_id), d_model=256)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(1000):
    optimizer.zero_grad()
    batch_loss = 0
    for input_ids, target_ids in zip(input_batch, target_batch):
        logits = model(input_ids)

        logits_flatten = logits.reshape(-1, 6)
        target_flatten = target_ids.reshape(-1)

        loss = F.cross_entropy(logits_flatten, target_flatten)
        loss.backward()
        batch_loss += loss

    optimizer.step()
    if step % 50 == 0:
        print(f"Step {step}, Loss: {batch_loss / len(input_batch):.4f}")

model.eval()

checkpoint_path = Path(__file__).with_name("tiny_transformer.pt")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "token_to_id": token_to_id,
    },
    checkpoint_path,
)

id_to_token = {idx: token for token, idx in token_to_id.items()}
# 1. 自动构建所有需要测试的“前缀 -> 标准答案”对照表
eval_pairs = {}
for text in texts:
    for start in range(len(text) - 1):  # 依次截取从第 0, 1, 2, 3 个字开始的所有后缀
        target_full = text[start:]      # 标准完整片段，例如 "我爱机器人", "爱机器人", "机器人", "器人"
        prompt = target_full[0]         # 取首字作为输入提示词，例如 "我", "爱", "机", "器"
        # 去重（因为 "爱机器人" 在两句话里都有，只测一次即可）
        if prompt not in eval_pairs:
            eval_pairs[prompt] = target_full

# 2. 逐个生成并进行自动评价
correct_count = 0
print("=== 全量前缀生成与自动评价 ===")

with torch.no_grad():
    for prompt, expected in eval_pairs.items():
        prefix_ids = torch.tensor([[token_to_id[prompt]]], dtype=torch.long)

        # 差几个字就生成几步
        steps = len(expected) - 1
        for _ in range(steps):
            logits = model(prefix_ids)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            prefix_ids = torch.cat((prefix_ids, next_id), dim=1)

        generated = "".join([id_to_token[idx] for idx in prefix_ids[0].tolist()])

        # 3. 评价判定
        is_match = (generated == expected)
        if is_match:
            correct_count += 1
        status = "✅ 完美匹配" if is_match else f"❌ 预测偏差 (期望: {expected})"

        print(f"输入: '{prompt}'  -->  生成: '{generated}'  |  评价: {status}")

accuracy = (correct_count / len(eval_pairs)) * 100
print(f"\n总结：共测试 {len(eval_pairs)} 个起始字，完全匹配 {correct_count} 个，准确率: {accuracy:.1f}%")
# Step 0, Loss: 1.5512
# Step 50, Loss: 0.1327
# Step 100, Loss: 0.0474
# Step 150, Loss: 0.0269
# Step 200, Loss: 0.0183
# Step 250, Loss: 0.0136
# Step 300, Loss: 0.0108
# Step 350, Loss: 0.0089
# Step 400, Loss: 0.0075
# Step 450, Loss: 0.0065
# Step 500, Loss: 0.0057
# Step 550, Loss: 0.0051
# Step 600, Loss: 0.0046
# Step 650, Loss: 0.0042
# Step 700, Loss: 0.0038
# Step 750, Loss: 0.0035
# Step 800, Loss: 0.0033
# Step 850, Loss: 0.0030
# Step 900, Loss: 0.0028
# Step 950, Loss: 0.0027
# Step 0, Loss: 1.5560
# Step 50, Loss: 0.1343
# Step 100, Loss: 0.0476
# Step 150, Loss: 0.0270
# Step 200, Loss: 0.0183
# Step 250, Loss: 0.0137
# Step 300, Loss: 0.0108
# Step 350, Loss: 0.0089
# Step 400, Loss: 0.0076
# Step 450, Loss: 0.0065
# Step 500, Loss: 0.0058
# Step 550, Loss: 0.0051
# Step 600, Loss: 0.0046
# Step 650, Loss: 0.0042
# Step 700, Loss: 0.0038
# Step 750, Loss: 0.0035
# Step 800, Loss: 0.0033
# Step 850, Loss: 0.0030
# Step 900, Loss: 0.0028
# Step 950, Loss: 0.0027