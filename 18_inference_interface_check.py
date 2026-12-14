# 本页总结：直接加载12.pt到统一模型，连续两次调用generate并比较输出，
# 检查每次生成从新缓存开始；教师另在内存验证整段/增量logits及停止条件。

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
source_ids = torch.tensor([[1, 2, 4, 5, 6]], dtype=torch.long)

with torch.no_grad():
    first = model.generate(source_ids, bos_id=0, eos_id=7)
    second = model.generate(source_ids, bos_id=0, eos_id=7)

print(first)
print(second)
print(torch.equal(first, second))