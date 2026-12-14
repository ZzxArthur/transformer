# 本页总结：在九组中英配对上训练已有模型，使用Adam和先升后降的warmup学习率。
# 已实现训练与生成；最终loss和训练/留出整句匹配统计由AI助手辅助补充。

import importlib
import torch
import torch.nn.functional as F
from pathlib import Path

import math

PAD_ID = 8
BOS_ID = 0
EOS_ID = 7
torch.manual_seed(42)

TinyTransformerSeq2Seq = importlib.import_module(
    "07_encoder_decoder_model"
).TinyTransformerSeq2Seq

encoder_token_to_id = {
    "我": 0, "你": 1, "爱": 2, "看": 3,
    "机": 4, "器": 5, "人": 6, "书": 7,
    "<PAD>": PAD_ID,
}

decoder_token_to_id = {
    "<BOS>": BOS_ID, "I": 1, "you": 2, "love": 3, "read": 4,
    "robots": 5, "books": 6, "<EOS>": EOS_ID, "<PAD>": PAD_ID,
}
vocab_size = 9
# Training pairs (9 samples):
# 1. 我 -> I
# 2. 你 -> you
# 3. 我爱机器人 -> I love robots
# 4. 我爱书 -> I love books
# 5. 你爱书 -> you love books
# 6. 我看机器人 -> I read robots
# 7. 你看机器人 -> you read robots
# 8. 我看书 -> I read books
# 9. 你看书 -> you read books
# Held-out pair (1 sample, evaluation only):
# - 你爱机器人 -> you love robots
#
# TODO:
# 1. Encode all 9 training pairs (pad source to length 5, target_full to length 5).
encoder_texts = ["我", "你", "我爱机器人", "我爱书", "你爱书", "我看机器人", "你看机器人", "我看书", "你看书"]
decoder_texts = ["I", "you", "I love robots", "I love books", "you love books", "I read robots",
                 "you read robots", "I read books", "you read books"]
encoder_batch_ids = []
decoder_batch_ids = []

for encoder_text, decoder_text in zip(encoder_texts, decoder_texts):
    encoder_tokens = list(encoder_text)
    decoder_tokens = ["<BOS>"] + decoder_text.split() + ["<EOS>"]
    encoder_token_id = [encoder_token_to_id[ids] for ids in encoder_tokens]
    decoder_token_id = [decoder_token_to_id[ids] for ids in decoder_tokens]

    encoder_batch_ids.append(encoder_token_id)
    decoder_batch_ids.append(decoder_token_id)

max_encoder_len = max(len(x) for x in encoder_batch_ids)
max_decoder_len = max(len(x) for x in decoder_batch_ids)

padded_encoder_ids = [
    seq + [PAD_ID]*(max_encoder_len - len(seq))
    for seq in encoder_batch_ids]

padded_decoder_ids = [
    seq + [PAD_ID]*(max_decoder_len - len(seq))
    for seq in decoder_batch_ids
]

input_ids = torch.tensor(padded_encoder_ids, dtype=torch.long)
target_ids = torch.tensor(padded_decoder_ids, dtype=torch.long)

output_ids = target_ids[:, :-1]
labels = target_ids[:, 1:]
# 2. Train with Adam for 500 updates, using 100 warmup steps.
d_model = 16
model = TinyTransformerSeq2Seq(d_model=d_model, vocab_size=vocab_size, PAD_ID=PAD_ID)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.98),
    eps=1e-9,
)
warmup = 100
for step in range(1, 501):
    lr = min(1 / math.sqrt(step), step / warmup**1.5) / math.sqrt(d_model)
    optimizer.param_groups[0]["lr"] = lr
    optimizer.zero_grad()
    logits = model(input_ids, output_ids)
    logits_flatten = logits.reshape(-1, vocab_size)
    labels_flatten = labels.reshape(-1)

    loss = F.cross_entropy(logits_flatten, labels_flatten, ignore_index=PAD_ID)
    loss.backward()
    with torch.no_grad():
        optimizer.step()

    if step % 100 == 0 or step == 1:
        print(f"step:{step}, loss:{loss}, lr:{lr}")


if __name__ == "__main__":
    model.eval()

    encoder_id_to_token = {id: token for token, id in encoder_token_to_id.items()}
    decoder_id_to_token = {id: token for token, id in decoder_token_to_id.items()}

    eval_texts = ["你爱机器人", "我爱机器人", "我爱看机器人", "我爱看书"]
    eval_batch_ids = []
    for eval_text in eval_texts:
        eval_tokens = list(eval_text)
        eval_token_id = [encoder_token_to_id[ids] for ids in eval_tokens]
        eval_input_id = torch.tensor(eval_token_id, dtype=torch.long)

        source_id = eval_input_id.unsqueeze(0) # [1, 5]
        with torch.no_grad():
            output_id = model.generate(source_id, BOS_ID, EOS_ID)
        result_tokens = [decoder_id_to_token[idx.item()] for idx in output_id[0]]
        input_tokens = [
            encoder_id_to_token[idx.item()] for idx in source_id[0]
            if idx.item() != PAD_ID
            ]
        print(input_tokens, result_tokens)

    # 以下最终loss和整句匹配统计由AI助手辅助补充。
    with torch.no_grad():
        final_logits = model(input_ids, output_ids)
        final_loss = F.cross_entropy(
            final_logits.reshape(-1, vocab_size), labels.reshape(-1),
            ignore_index=PAD_ID,
        )
        train_matches = 0
        for i, expected_text in enumerate(decoder_texts):
            generated_ids = model.generate(input_ids[i:i+1], BOS_ID, EOS_ID)
            expected_ids = [BOS_ID] + [
                decoder_token_to_id[token] for token in expected_text.split()
            ] + [EOS_ID]
            train_matches += generated_ids[0].tolist() == expected_ids

        held_source_ids = torch.tensor(
            [[encoder_token_to_id[token] for token in "你爱机器人"]],
            dtype=torch.long,
        )
        held_ids = model.generate(held_source_ids, BOS_ID, EOS_ID)
        held_expected = [BOS_ID] + [
            decoder_token_to_id[token] for token in ["you", "love", "robots"]
        ] + [EOS_ID]
        held_match = held_ids[0].tolist() == held_expected

    print(f"final_loss:{final_loss.item():.8f}")
    print(f"Train match: {train_matches}/{len(decoder_texts)}")
    print(f"Held-out match: {int(held_match)}/1")
    # 以上评估统计由AI助手辅助补充，训练和模型核心保持原样。
