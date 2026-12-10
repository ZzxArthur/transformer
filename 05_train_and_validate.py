# 本页总结：划分训练句与验证句，在训练过程中定期计算两组 loss，观察拟合与过拟合。
# 以验证集 loss 选择并保存最佳检查点，同时记录对应的训练步数和验证损失。

import torch
import importlib
import torch.nn.functional as F

from pathlib import Path

torch.manual_seed(42)
train_texts = [
    "我爱机器人", "我看机器人",
    "你爱机器人", "你看机器人",
    "他爱机器人", "她看机器人",
]

val_texts = [
    "他看机器人",
    "她爱机器人",
]

tokens = sorted(set("".join(train_texts))) # 提取去重字符并排序
token_to_id = {token: idx for idx, token in enumerate(tokens)} # 枚举, 给每一个字符分配一个id
vocab_size = len(token_to_id)  # 9

batch_ids = []
for text in train_texts:
    tokens = list(text)
    token_id = [token_to_id[token] for token in tokens]
    batch_ids.append(token_id)

batch_ids = torch.tensor(batch_ids, dtype=torch.long)
input_ids = batch_ids[:, :-1]
target_ids = batch_ids[:, 1:]

val_batch_ids = []
for val_text in val_texts:
    val_tokens = list(val_text)
    val_token_id = [token_to_id[val_token] for val_token in val_tokens]
    val_batch_ids.append(val_token_id)

val_batch_ids = torch.tensor(val_batch_ids, dtype=torch.long)
val_input_ids = val_batch_ids[:, :-1]
val_target_ids = val_batch_ids[:, 1:]


model_module = importlib.import_module("04_transformer_model")
TinyTransformerLM = model_module.TinyTransformerLM

model = TinyTransformerLM(vocab_size=vocab_size, d_model=16)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

best_val_loss = float('inf')
best_step = 0
for step in range(1, 1 + 3000):
    logits = model(input_ids)
    logits_flatten = logits.reshape(-1, vocab_size)
    target_flatten = target_ids.reshape(-1)

    optimizer.zero_grad()
    loss = F.cross_entropy(logits_flatten, target_flatten)
    loss.backward()
    with torch.no_grad():
        optimizer.step()

    if step % 50 == 0:
        model.eval()
        with torch.no_grad():
            train_logits = model(input_ids)
            train_loss = F.cross_entropy(
                train_logits.reshape(-1, vocab_size),
                target_ids.reshape(-1),
            )

            val_logits = model(val_input_ids)
            val_loss = F.cross_entropy(
                val_logits.reshape(-1, vocab_size),
                val_target_ids.reshape(-1)
                )
            if best_val_loss >= val_loss.item():
                best_val_loss = val_loss.item()
                best_step = step
                checkpoint_path = Path(__file__).with_name("tiny_transformer_validation_best.pt")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "token_to_id": token_to_id,
                        "step": best_step,
                        "val_loss": best_val_loss,
                    },
                    checkpoint_path,
                )
        print(f"step {step}, 训练集loss {train_loss.item():.6f}, 验证集loss {val_loss.item():.6f}")
        model.train()

print(best_step, best_val_loss)

