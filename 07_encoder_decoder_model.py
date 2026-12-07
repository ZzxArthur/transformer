import importlib
import torch
import torch.nn as nn

EncoderBlock = importlib.import_module("06_encoder_block").EncoderBlock
DecoderBlock = importlib.import_module("06_decoder_block").DecoderBlock


class TinyTransformerSeq2Seq(nn.Module):
    def __init__(self):
        super().__init__()

        self.input_embedding = nn.Embedding(num_embeddings=6, embedding_dim=16)
        self.input_position_embedding = nn.Embedding(num_embeddings=8, embedding_dim=16)
        self.output_embedding = nn.Embedding(num_embeddings=6, embedding_dim=16)
        self.output_position_embedding = nn.Embedding(num_embeddings=8, embedding_dim=16)

        self.encoder_blocks = nn.Sequential(
            EncoderBlock(),
            EncoderBlock()
        )
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_model=16) for _ in range(2)
        ])

        self.target_vocab_projected = nn.Linear(16, 6)

    def forward(self, input_ids, output_ids):
        input_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.input_embedding(input_ids) + self.input_position_embedding(input_position)
        output_position = torch.arange(output_ids.shape[1], device=output_ids.device)
        y = self.output_embedding(output_ids) + self.output_position_embedding(output_position)

        memory = self.encoder_blocks(x)

        for block in self.decoder_blocks:
            y = block(y, memory)

        output_logits = self.target_vocab_projected(y)
        return output_logits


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