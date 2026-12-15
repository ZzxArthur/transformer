# 本页总结：检查已有完整模型在绝对位置和RoPE两种模式下，整段Decoder与逐token缓存的logits是否一致。
# 复用同一份Encoder memory和各层Cross-Attention缓存，检查两层Self-Attention缓存的长度增长。

import importlib

import torch

TinyTransformerSeq2Seq = importlib.import_module(
    "07_encoder_decoder_model"
).TinyTransformerSeq2Seq


@torch.no_grad()
def compare_decoder_paths(model, source_ids, target_ids):
    """Compare full-prefix and cached decoding for the same fixed target tokens."""
    model.eval()
    assert all(block.use_rope == model.use_rope for block in model.decoder_blocks)

    # Encode once; every decoder layer reads the same final memory.
    memory, source_valid = model.encoder(source_ids)
    full_logits = model.decoder(target_ids, memory, source_valid)

    cross_caches = [
        block.model.project_memory(memory) for block in model.decoder_blocks
    ]
    self_caches = [None for _ in model.decoder_blocks]
    step_logits = []

    for t in range(target_ids.shape[1]):
        current_ids = target_ids[:, t:t + 1]
        logits, self_caches = model.decoder_step(
            current_ids, t, source_valid, self_caches, cross_caches
        )
        step_logits.append(logits)

        # Each layer caches past/current tokens, including the new position t.
        for k_cache, v_cache in self_caches:
            assert k_cache.shape == v_cache.shape
            assert k_cache.shape[2] == t + 1

    cached_logits = torch.cat(step_logits, dim=1)
    assert full_logits.shape == cached_logits.shape
    assert torch.isfinite(full_logits).all()
    assert torch.isfinite(cached_logits).all()

    max_error = (full_logits - cached_logits).abs().max().item()
    assert torch.allclose(full_logits, cached_logits, atol=1e-5), (
        f"Full/cached logits differ: max_error={max_error:.8g}"
    )
    return max_error


def main():
    torch.set_num_threads(2)
    source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
    target_ids = torch.tensor([[0, 2, 3, 5]], dtype=torch.long)

    print("源句：你爱机器人；固定目标前缀：<BOS> you love robots")
    for use_rope in (False, True):
        torch.manual_seed(42)
        model = TinyTransformerSeq2Seq(
            d_model=16, vocab_size=9, PAD_ID=8, max_len=10,
            use_rope=use_rope,
        ).cpu()
        max_error = compare_decoder_paths(model, source_ids, target_ids)
        mode = "RoPE" if use_rope else "Absolute"
        print(
            f"{mode}: logits=[1,4,9], max_error={max_error:.8g}, "
            "allclose=True；两层缓存长度均为1→2→3→4"
        )


if __name__ == "__main__":
    main()

# 本文件主要代码由 AI 助手完成。
