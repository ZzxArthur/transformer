# 本页总结：目标：为单个 DecoderBlock 实现自注意力 KV Cache，每步只处理一个新 token，
# 复用历史 K、V，并将四次增量输出与同一层的整段计算结果进行数值对照。
# 当前状态：尚未编写实现。

import importlib
import torch

from pathlib import Path

# 1. 读取检查点
checkpoint = torch.load(
    Path(__file__).with_name("12.pt"),
    map_location="cpu",
    weights_only=True,
)

encoder_token_to_id = checkpoint["encoder_token_to_id"]
decoder_token_to_id = checkpoint["decoder_token_to_id"]

# 2. 导入模型类，创建与训练时相同的结构
TinyTransformerSeq2Seq = importlib.import_module(
    "07_encoder_decoder_model"
).TinyTransformerSeq2Seq

model = TinyTransformerSeq2Seq(
    d_model=16,
    vocab_size=len(decoder_token_to_id),
    PAD_ID=encoder_token_to_id["<PAD>"],
    max_len=10,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

block = model.decoder_blocks[0]

source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)
target_ids = torch.tensor([[0, 2, 3, 5]], dtype=torch.long)

