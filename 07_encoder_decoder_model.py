# 本页总结：组装两层 Encoder 和两层 Decoder，结合两侧的 token 与位置 embedding，输出目标词表 logits。
# 提供独立的 encoder、decoder 接口：前者返回 memory 与源有效位置表，后者接收目标前缀；
# forward 将两个接口连接起来，生成时也可以编码一次后反复复用 memory。

import importlib
import torch
import torch.nn as nn

EncoderBlock = importlib.import_module("06_encoder_block").EncoderBlock
DecoderBlock = importlib.import_module("06_decoder_block").DecoderBlock


class TinyTransformerSeq2Seq(nn.Module):
    def __init__(self, d_model=16, vocab_size=6, PAD_ID=6, max_len=10):
        super().__init__()
        self.PAD_ID = PAD_ID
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
            DecoderBlock(d_model) for _ in range(2)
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
        decoder_x = self.decoder_embedding(decoder_ids) + \
                    self.decoder_position_embedding(decoder_position)

        for decoder_block in self.decoder_blocks:
            decoder_x = decoder_block(decoder_x, memory, source_valid, target_valid)
        logits = self.target_vocab_projected(decoder_x)
        return logits

    def forward(self, encoder_ids, decoder_ids):
        memory, source_valid = self.encoder(encoder_ids)
        logits = self.decoder(decoder_ids, memory, source_valid)

        return logits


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
