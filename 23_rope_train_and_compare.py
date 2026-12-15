# 本页总结：使用相同初始化、九组训练数据、Adam和warmup，比较绝对位置与Decoder侧RoPE。
# 打印更新后的普通交叉熵、训练/单留出句匹配和CPU训练耗时；复查训练后的整段/缓存一致性。
# 本脚本不加载或保存权重；Encoder和Cross-Attention沿用已有实现。

import importlib
import math
import time

import torch
import torch.nn.functional as F

TinyTransformerSeq2Seq = importlib.import_module(
    "07_encoder_decoder_model"
).TinyTransformerSeq2Seq
compare_decoder_paths = importlib.import_module(
    "22_rope_decoder_integration"
).compare_decoder_paths

SEED = 42
D_MODEL = 16
VOCAB_SIZE = 9
PAD_ID, BOS_ID, EOS_ID = 8, 0, 7
STEPS = 500
WARMUP = 100

encoder_token_to_id = {
    "我": 0, "你": 1, "爱": 2, "看": 3,
    "机": 4, "器": 5, "人": 6, "书": 7, "<PAD>": PAD_ID,
}
decoder_token_to_id = {
    "<BOS>": BOS_ID, "I": 1, "you": 2, "love": 3, "read": 4,
    "robots": 5, "books": 6, "<EOS>": EOS_ID, "<PAD>": PAD_ID,
}
decoder_id_to_token = {idx: token for token, idx in decoder_token_to_id.items()}

TRAIN_PAIRS = [
    ("我", "I"),
    ("你", "you"),
    ("我爱机器人", "I love robots"),
    ("我爱书", "I love books"),
    ("你爱书", "you love books"),
    ("我看机器人", "I read robots"),
    ("你看机器人", "you read robots"),
    ("我看书", "I read books"),
    ("你看书", "you read books"),
]
HELD_OUT_PAIR = ("你爱机器人", "you love robots")


def main():
    torch.set_num_threads(2)

    # Pad first, then shift the complete target sequence by one position.
    source_rows = []
    target_rows = []
    for source_text, target_text in TRAIN_PAIRS:
        source = [encoder_token_to_id[token] for token in source_text]
        target = [BOS_ID] + [
            decoder_token_to_id[token] for token in target_text.split()
        ] + [EOS_ID]
        source_rows.append(source + [PAD_ID] * (5 - len(source)))
        target_rows.append(target + [PAD_ID] * (5 - len(target)))

    source_ids = torch.tensor(source_rows, dtype=torch.long)
    target_full = torch.tensor(target_rows, dtype=torch.long)
    target_ids = target_full[:, :-1]
    labels = target_full[:, 1:]
    valid_labels = (labels != PAD_ID).sum().item()

    held_source_text, held_target_text = HELD_OUT_PAIR
    held_source_ids = torch.tensor([
        [encoder_token_to_id[token] for token in held_source_text]
    ], dtype=torch.long)
    held_expected = [BOS_ID] + [
        decoder_token_to_id[token] for token in held_target_text.split()
    ] + [EOS_ID]

    print(
        f"CPU线程数=2；source={list(source_ids.shape)}，"
        f"target_input={list(target_ids.shape)}；有效标签/更新={valid_labels}"
    )
    print(
        f"每模式{STEPS}次全批更新，共{STEPS * valid_labels}个有效标签；"
        f"Adam betas=(0.9,0.98), eps=1e-9, warmup={WARMUP}；普通CE。"
    )
    results = []

    for use_rope in (False, True):
        # Reset before each model; create a fresh optimizer with no shared state.
        torch.manual_seed(SEED)
        model = TinyTransformerSeq2Seq(
            d_model=D_MODEL, vocab_size=VOCAB_SIZE, PAD_ID=PAD_ID,
            max_len=10, use_rope=use_rope,
        ).cpu()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9,
        )
        mode = "RoPE" if use_rope else "Absolute"
        print(f"\n[{mode}] 从相同seed={SEED}的新初始化开始训练")
        model.train()
        start = time.perf_counter()

        for step in range(1, STEPS + 1):
            lr = min(
                1 / math.sqrt(step), step / WARMUP**1.5,
            ) / math.sqrt(D_MODEL)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad()
            logits = model(source_ids, target_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                ignore_index=PAD_ID,
            )
            loss.backward()
            optimizer.step()

            if step == 1 or step % 100 == 0:
                print(f"step={step:3d}, loss={loss.item():.8f}, lr={lr:.8f}")

        train_seconds = time.perf_counter() - start
        model.eval()
        with torch.no_grad():
            final_logits = model(source_ids, target_ids)
            final_ce = F.cross_entropy(
                final_logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                ignore_index=PAD_ID,
            ).item()

            train_matches = 0
            for i, (source_text, _) in enumerate(TRAIN_PAIRS):
                generated = model.generate(
                    source_ids[i:i + 1], BOS_ID, EOS_ID, max_len=7,
                )[0].tolist()
                expected = target_full[i][target_full[i] != PAD_ID].tolist()
                matched = generated == expected
                train_matches += int(matched)
                if not matched:
                    tokens = [decoder_id_to_token[idx] for idx in generated]
                    print(f"训练句未匹配：{source_text} -> {' '.join(tokens)}")

            held_generated = model.generate(
                held_source_ids, BOS_ID, EOS_ID, max_len=7,
            )[0].tolist()
            held_match = held_generated == held_expected
            held_tokens = [decoder_id_to_token[idx] for idx in held_generated]

        # Check the trained weights, using the same fixed target tokens in both paths.
        cache_error = compare_decoder_paths(
            model, held_source_ids, torch.tensor([held_expected[:-1]]),
        )
        print(f"留出句：{held_source_text} -> {' '.join(held_tokens)}")
        print(f"期望：<BOS> {held_target_text} <EOS>；匹配={held_match}")
        results.append((
            mode, final_ce, train_matches, int(held_match), train_seconds, cache_error,
        ))

    print("\nmode        final_CE    train_match  heldout_match  train_s  cache_max_diff")
    for mode, ce, train_match, held_match, seconds, error in results:
        print(
            f"{mode:10s}  {ce:.8f}  {train_match}/9          "
            f"{held_match}/1            {seconds:.2f}     {error:.3e}"
        )
    print("耗时只包含CPU训练循环，不包含生成与缓存验证；未使用GPU。")
    print("本实验只有一个随机种子和一条留出句，不能据此判断两种位置机制的普适优劣。")


if __name__ == "__main__":
    main()

# 本文件主要代码由 AI 助手完成。
