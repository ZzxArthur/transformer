# 本页总结：从 tiny_transformer.pt 读取词表和模型参数，重建语言模型并恢复权重。
# 随后从多个起始字逐 token 生成，检查保存后的模型能否复现相应句子片段。

import torch
import importlib
from pathlib import Path

TinyTransformerLM = importlib.import_module(
    "04_transformer_model"
).TinyTransformerLM

checkpoint_path = Path(__file__).with_name("tiny_transformer.pt")
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)

token_to_id = checkpoint["token_to_id"]

model = TinyTransformerLM(vocab_size=len(token_to_id))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

id_to_token = {idx: token for token, idx in token_to_id.items()}
# 1. 自动构建所有需要测试的“前缀 -> 标准答案”对照表
eval_pairs = {}
texts = ["我爱机器人", "你爱机器人"]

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