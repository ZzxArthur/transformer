# 本页总结：扩大为九组中英训练配对，分别统计训练句和留出句“你爱机器人”的整句匹配情况。
# 比较留出句首词 I、you 的预测概率，并额外观察新句式的生成结果，诊断源信息的使用情况。

import importlib
import torch
import torch.nn.functional as F
from pathlib import Path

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
# 2. Train TinyTransformerSeq2Seq(vocab_size=9, PAD_ID=PAD_ID) with SGD(lr=0.05) for 1500 steps.
model = TinyTransformerSeq2Seq(vocab_size=vocab_size, PAD_ID=PAD_ID)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(1, 501):
    optimizer.zero_grad()
    logits = model(input_ids, output_ids)
    logits_flatten = logits.reshape(-1, vocab_size)
    labels_flatten = labels.reshape(-1)

    loss = F.cross_entropy(logits_flatten, labels_flatten, ignore_index=PAD_ID)
    loss.backward()
    with torch.no_grad():
        optimizer.step()

    if step % 100 == 0:
        print(f"step:{step}, loss:{loss}")

checkpoint_path = Path(__file__).with_name("12.pt")
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "encoder_token_to_id": encoder_token_to_id,
        "decoder_token_to_id": decoder_token_to_id,
    },
    checkpoint_path,
)
# 3. In eval() + no_grad(), autoregressively generate all 9 training sources and 1 held-out source
#    (start from [[BOS_ID]], stop at EOS_ID or max length 7).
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
        with torch.no_grad():
            source_id = eval_input_id.unsqueeze(0)
            output_id = torch.tensor([[0]], dtype=torch.long)

            while output_id[0, -1].item() != EOS_ID and output_id.shape[1] < max_decoder_len+2:
                logits = model(source_id, output_id)
                next_token_logits = logits[:, -1, :] # 只取最后一个时间步, shape[1, vocab_size]
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                output_id = torch.cat([output_id, next_token_id], dim=1)

            result_tokens = [decoder_id_to_token[idx.item()] for idx in output_id[0]]
            input_tokens = [
                encoder_id_to_token[idx.item()] for idx in source_id[0]
                if idx.item() != PAD_ID
                ]
            print(input_tokens, result_tokens)

    # 4. Print train match count (x/9) and held-out match count (x/1) separately.
    def decode_text(text):
        """Autoregressively decode a Chinese source string from BOS to EOS."""
        src_id = torch.tensor([[encoder_token_to_id[c] for c in text]], dtype=torch.long)
        out_id = torch.tensor([[BOS_ID]], dtype=torch.long)
        with torch.no_grad():
            while out_id[0, -1].item() != EOS_ID and out_id.shape[1] < 7:
                nxt = model(src_id, out_id)[:, -1, :].argmax(-1, keepdim=True)
                out_id = torch.cat([out_id, nxt], dim=1)
        return [decoder_id_to_token[i.item()] for i in out_id[0]]

    train_ok = sum(
        decode_text(s) == ["<BOS>"] + t.split() + ["<EOS>"]
        for s, t in zip(encoder_texts, decoder_texts)
    )
    held_pred = decode_text("你爱机器人")
    held_ok = held_pred == ["<BOS>", "you", "love", "robots", "<EOS>"]
    print(f"Train match: {train_ok}/{len(encoder_texts)}")
    print(f"Held-out match: {int(held_ok)}/1 -> {held_pred}")

    # 5. Diagnosis: for held-out "你爱机器人" with prefix [[BOS_ID]], print softmax probabilities
    #    of "I" (id=1) and "you" (id=2).
    diag_src = torch.tensor([[encoder_token_to_id[c] for c in "你爱机器人"]], dtype=torch.long)
    with torch.no_grad():
        probs = F.softmax(model(diag_src, torch.tensor([[BOS_ID]]))[:, -1, :], dim=-1)[0]
    print(f"p(I)={probs[1].item():.6f}, p(you)={probs[2].item():.6f}")
