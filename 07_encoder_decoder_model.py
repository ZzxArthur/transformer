# 本页总结：组装两层 Encoder 和两层 Decoder，结合两侧的 token 与位置 embedding，输出目标词表 logits。
# 提供独立的 encoder、decoder 接口：前者返回 memory 与源有效位置表，后者接收目标前缀；
# forward 将两个接口连接起来；decoder_step负责单token位置嵌入、两层缓存传递和词表投影。
# generate管理源编码、各层缓存与逐词循环；统一接口已通过加载、生成和数值一致性检查。

import importlib
import torch
import torch.nn as nn

EncoderBlock = importlib.import_module("06_encoder_block").EncoderBlock
DecoderBlock = importlib.import_module("06_decoder_block").DecoderBlock


class TinyTransformerSeq2Seq(nn.Module):
    def __init__(self, d_model=16, vocab_size=6, PAD_ID=6, max_len=10, use_rope=False):
        super().__init__()
        self.PAD_ID = PAD_ID
        self.use_rope = use_rope
        self.encoder_embedding = nn.Embedding(num_embeddings=vocab_size,
                                            embedding_dim=d_model)
        self.encoder_position_embedding = nn.Embedding(num_embeddings=max_len,
                                                    embedding_dim=d_model)
        self.decoder_embedding = nn.Embedding(num_embeddings=vocab_size,
                                             embedding_dim=d_model)
        self.decoder_position_embedding = nn.Embedding(num_embeddings=max_len,
                                                      embedding_dim=d_model)

        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(d_model) for _ in range(2)
        ])
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_model, use_rope) for _ in range(2)
        ])

        self.target_vocab_projected = nn.Linear(d_model, vocab_size)

    def encoder(self, encoder_ids):
        source_valid = encoder_ids != self.PAD_ID

        encoder_position = torch.arange(encoder_ids.shape[1], device=encoder_ids.device)
        encoder_x = self.encoder_embedding(encoder_ids) + \
                        self.encoder_position_embedding(encoder_position)
        memory = encoder_x
        for encoder_block in self.encoder_blocks:
            memory = encoder_block(memory, source_valid)
        return memory, source_valid

    def decoder(self, decoder_ids, memory, source_valid):
        target_valid = decoder_ids != self.PAD_ID
        decoder_position = torch.arange(decoder_ids.shape[1], device=decoder_ids.device)
        if self.use_rope:
            decoder_x = self.decoder_embedding(decoder_ids)
        else:
            decoder_x = self.decoder_embedding(decoder_ids) + \
                    self.decoder_position_embedding(decoder_position)

        for decoder_block in self.decoder_blocks:
            decoder_x = decoder_block(decoder_x, memory, source_valid, target_valid)
        logits = self.target_vocab_projected(decoder_x)
        return logits

    def decoder_step(self, current_ids, position, source_valid, self_caches, cross_caches):
        position_ids = torch.tensor([position], dtype=torch.long, device=current_ids.device)
        if self.use_rope:
            x_new = self.decoder_embedding(current_ids)
        else:
            x_new = self.decoder_embedding(current_ids) + self.decoder_position_embedding(position_ids)
            
        for i, decoder_block in enumerate(self.decoder_blocks):
            y_new, self_caches[i] = decoder_block.forward_step(
                x_new, source_valid, self_caches[i], cross_caches[i], position_ids
            )
            x_new = y_new
        logits = self.target_vocab_projected(y_new)
        return logits, self_caches

    def forward(self, encoder_ids, decoder_ids):
        memory, source_valid = self.encoder(encoder_ids)
        logits = self.decoder(decoder_ids, memory, source_valid)
        return logits

    def generate(self, source_ids, bos_id, eos_id, max_len=7):
        memory, source_valid = self.encoder(source_ids)
        cross_caches = [block.model.project_memory(memory) for block in self.decoder_blocks]
        self_caches = [None for _ in self.decoder_blocks]
        output_ids = torch.tensor(
            [[bos_id]], dtype=torch.long, device=source_ids.device
        )
        while output_ids[:, -1].item() != eos_id and output_ids.shape[1] < max_len:
            current_ids = output_ids[:, -1:]
            position = output_ids.shape[1] - 1
            logits, self_caches = self.decoder_step(
                current_ids,
                position,
                source_valid,
                self_caches,
                cross_caches,
            )
            next_token_logits = logits[:, -1, :]
            next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            output_ids = torch.cat([output_ids, next_token_id], dim=1)
        return output_ids


if __name__ == "__main__":
    input_ids = torch.tensor([
        [0, 1, 2, 3, 4],
        [5, 1, 2, 3, 4],
    ], dtype=torch.long)

    output_ids = torch.tensor([
        [0, 1, 3, 4],
        [0, 2, 3, 4],
    ], dtype=torch.long)
    encoder_decoder_Transformer = TinyTransformerSeq2Seq()
    output_logits = encoder_decoder_Transformer(input_ids, output_ids)
    print(output_logits.shape)
    probs = torch.softmax(output_logits, dim=-1)
    print(probs)
    print(probs.sum(dim=-1))
