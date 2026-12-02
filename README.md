# Transformer 学习

更新：2026-12-02。课程目录为 `/home/hatepp/SSD512/transformer`，使用独立 Conda 环境 `transformer-learning`。当前核心目标是理解并亲手实现 Transformer。先做一个能训练、生成文本的小型 decoder-only 语言模型，再补齐原始 encoder–decoder 结构。既有 VLA 练习不作为当前作业。

当前练习：[04_transformer_block.py](04_transformer_block.py)，新建空文件，由用户在已通过的批量多头注意力基础上，实现原文顺序的残差、LayerNorm 与 FFN，并接词表头和 CE。模块 1、2、3 当前样本 CPU 前向均已验收，尚未更新参数或训练；原代码保留。

## 教与学的分工

- 教师先讲整体目标、直觉、输入输出、shape/dtype 和必要 API，再布置一个完整模块。
- 2026-12-01 起按用户要求结合论文原文、算法原理与公式：先定位原文章节/图/公式，再解释符号和设计理由，连接张量形状，最后由用户实现。当前原文为 [Attention Is All You Need（NeurIPS 2017 正式论文）](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。第一模块对应 §3.2、§3.2.1、图 2、公式 (1)，因果遮挡对应 §3.2.3；缩放的方差解释见第 4 页脚注 4。
- 原论文的完整模型是 encoder–decoder；本课程先实现小型 decoder-only 模型是一种教学安排。模块 4 先用原文的 Post-LN 与 ReLU；后续若比较 Pre-LN、GELU 等设计，明确标注与原文的区别。
- 用户写注意力、block、loss 和生成等学习核心；新练习先建空文件，函数参数由用户自行设计。
- 教师可准备环境、辅助可视化、检查运行与局部纠错。用户说“完成/下一步”时，先检查最新代码和必要运行证据，再推进下一模块。
- 有概念疑问就先解释。2026-12-01 用户明确纠正“别一直问”：先用少量问题判断基础，再完整讲解算法原理、公式和计算过程，安排一个完整模块的实现，最后围绕代码和运行结果问少量问题。避免连续问答代替教学或每次回答后机械追加问题；卡住时先补例子或提示。随机初始化的计算验证、实际参数更新、训练效果分别记录。
- AI 完成主体的正式代码按本目录 [AGENTS.md](AGENTS.md) 标注；临时验证用 stdin、`python -B` 或临时目录，结束后清理明确属于本次的产物。

## 环境已经准备好

独立环境位于 `/home/hatepp/miniconda3/envs/transformer-learning`，课程依赖安装在该环境内。原 `vla-learning` 环境继续保留，后续本课程使用新的解释器。

| 项目 | 实际版本 | 用途 |
| --- | --- | --- |
| Python | 3.12.16 | 运行脚本与标准库 |
| PyTorch | 2.15.0+cu132 | 张量、网络层、梯度和优化器；支持 CUDA，第一模块默认 CPU |
| NumPy | 2.2.6 | 辅助数值工具，第一模块不要求导入 |
| Matplotlib | 3.11.2 | 需要时查看注意力权重 |

直接依赖版本记录在 [requirements.txt](requirements.txt)，不是整个 Conda 环境的完整锁文件。当前无需预训练权重、外部语料、Hugging Face 模型或额外训练框架。

在新终端中使用课程环境：

```bash
cd /home/hatepp/SSD512/transformer
conda activate transformer-learning
```

本机已配置：在该目录及子目录打开新的交互式 Bash 终端时自动激活 `transformer-learning`；当前已经打开的终端可执行上述激活命令。

运行第一课：

```bash
cd /home/hatepp/SSD512/transformer
/home/hatepp/miniconda3/envs/transformer-learning/bin/python -B 01_self_attention.py
```

`01_self_attention.py` 已写入文字编码与 Embedding，并会打印输入和向量形状；接下来在同一文件继续实现注意力。若单独用 VS Code 打开本目录，`.vscode/settings.json` 已指向新的默认解释器并启用终端环境激活；编辑器若已有其他解释器选择，应通过 Python: Select Interpreter 选上述路径一次。

2026-12-01 新环境实际验证：`pip check` 无依赖冲突；PyTorch、NumPy、Matplotlib 均从 `transformer-learning` 自身目录导入；CPU 与 RTX 5060 Ti（CUDA runtime 13.2）上的 embedding → 官方因果 SDPA → logits → loss → backward → 一次 optimizer 更新均通过，内存绘图通过，新交互式 Bash 终端自动激活检查通过。验证使用 stdin 和自动清理的临时目录，未保存测试脚本、模型或图像。该结果证明环境接口可用，尚未完成用户的注意力实现或完整课程模型训练。

## 总路线

| 模块 | 核心问题 | 完整交付 |
| --- | --- | --- |
| 1. 单头自注意力 | 一个 token 如何读取上下文？ | 手写 Q/K/V、缩放点积、softmax、加权汇总和因果 mask；输出可检查的权重 |
| 2. 位置与语言模型数据 | 模型如何利用顺序、预测下一个 token？ | 加入位置表示，构造错位的输入/目标，解释 logits、标签和交叉熵的形状 |
| 3. 多头注意力 | 多个头怎样并行、拼接？ | 手写拆头、转置、注意力、拼接与输出投影，并核对单头情形 |
| 4. Transformer block 与完整模型 | 注意力如何与 FFN、残差和归一化组成网络？ | 先实现一个完整 Post-LN block，再组织为模型并堆叠、接词表头，完成一次实际参数更新 |
| 5. 训练与生成 | 怎样判断学到了规律，怎样逐 token 生成？ | 固定文本划分、训练/验证 loss、生成、保存与重载；记录预算与局限 |
| 6. 架构对照 | encoder、decoder 和 cross-attention 怎样衔接？ | 画出并追踪原始 encoder–decoder 的数据流，对照双向/因果/交叉注意力 |

不按时间自动通过。先用 CPU 和小模型，进入实际训练时根据机器资源决定规模；不在准备阶段承诺训练时长或文本质量。

## 当前模块 4：Transformer block

文件：[04_transformer_block.py](04_transformer_block.py)，新建为 0 字节空文件。当前目标是从已实现的因果多头注意力，组成一个完整 block，再计算下一 token logits 与 CE。本轮可继续用顺序脚本，不要求立即引入 `nn.Module`、堆叠或优化器；一个 block 前向通过后，再学习模型组织与一次参数更新。核心由用户写，01–03 原文件保留。

### 原文与本轮范围

- 原论文 §3.1、图 1 使用每个子层外的残差连接，以及加法之后的 LayerNorm，即 Post-LN；§3.3、公式 (2) 定义带 ReLU 的逐位置 FFN。
- 本课为因果 decoder-only block：`U=LN1(X+MHA(X))`，`Y=LN2(U+FFN(U))`。MHA 包含已完成的多头合并及注意力输出投影，不含词表头。encoder–decoder 中的 cross-attention 后续另学。
- `FFN(U)=ReLU(U W1+b1) W2+b2`；沿用 D=16，取中间宽度 d_ff=64，故为 16->64->16。原论文使用 512->2048->512；本轮只缩小宽度，保留其计算顺序。为便于检查，本轮不加 dropout。
- 残差为每个位置的原表示加上分支输出，两者末维必须一致。注意力汇总不同位置的信息；FFN 对每个位置分别进行同一组特征变换。

### 数据、接口与新 API

- 文本、词表、错位标签、位置表和未额外缩放的 X 均沿用最新模块 3：我=0/爱=1/机=2/器=3/人=4/你=5，B=2/T=4/D=16/H=2/head_dim=8，CPU/float32，种子 42。
- block 输入 X 与输出 Y 都为 `[2,4,16]`。U、MHA 输出和 FFN 输出亦为 `[2,4,16]`；FFN 中间层为 `[2,4,64]`。词表头在 block 之后输出 `[2,4,6]`，标签 `[2,4]`，展平后 CE 为标量。
- `nn.LayerNorm(normalized_shape=16)`：对每个 token 自己最后一维的 16 个特征计算均值和方差，形状不变；`eps` 默认 1e-5。内部为 `(x-mean)/sqrt(var+eps)*gamma+beta`，gamma/beta 是独立于输入的可学习参数，默认初始化为 1/0。两个子层各用一个独立的 LayerNorm，不能沿 T 或 batch 计算统计量。
- LayerNorm 例：`nn.LayerNorm(3)(torch.tensor([[1.,2.,3.]]))` 初始输出约为 `[[-1.2247,0.,1.2247]]`。
- `nn.ReLU()` 无必需参数，将负数置 0，非负数保留，输入输出形状相同；例 `nn.ReLU()(torch.tensor([-2.,0.,3.]))` 为 `[0.,0.,3.]`。
- FFN 两层为 `nn.Linear(16,64)` 和 `nn.Linear(64,16)`，中间 ReLU。沿用已理解的 Linear 只改变最后一维；第二层回到 16 以便与 U 相加。
- 可复制导入：`import math`、`import torch`、`from torch import nn`、`from torch.nn import functional as F`。用户可复用自己的模块 3，但不要导入会执行整段脚本的新工程框架；可先在本文件按理解复用相应实现。

英文职责注释供用户自行加入：

```text
Encode sequences and add position embeddings.
Compute causal multi-head attention with its output projection.
Add the attention residual and apply the first layer normalization.
Apply the position-wise feed-forward network.
Add the feed-forward residual and apply the second layer normalization.
Project block outputs to vocabulary logits and compute cross-entropy.
```

验收：明确保存 X、MHA 输出、U、FFN 输出和 Y，检查形状与有限值；词表 logits `[2,4,6]`、CE 有限且与手算一致。教师检查 LayerNorm 在最后特征轴计算、两个残差的加法对象和 Post-LN 顺序、FFN 含 ReLU 且逐位置处理、完整 logits 的因果性。尚未实现或运行本 block，不把新文件或 API 小例子算成模型训练。

参考：[原论文](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[LayerNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html)、[ReLU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ReLU.html)。

## 模块 3：多头因果自注意力（当前样本已验收）

目标：将单头的上下文汇总推广为多个并行的、各有 Q/K/V 投影的头。沿用模块 2 的字符数据、位置表示与下一 token 监督，本模块仍只完成一次前向，训练和参数更新按后续模块推进。

文件：[03_multi_head_attention.py](03_multi_head_attention.py)，由用户自行实现，保留 01、02。当前用户采用两组独立的 `16->8` Q/K/V 投影并显式拼接，数学上成立；先保留这种清晰写法完成整个模块，再学习合并投影与拆头布局。可以复用自己已理解的数据编码、位置向量和 CE，不直接调用 `nn.MultiheadAttention` 或 SDPA 代替本次核心计算；完成后教师用官方 SDPA 对照。

### 原文、原理与实现对应

原论文 §3.2.2、图 2：各头使用不同的可学习投影，分别完成注意力，再拼接并通过输出投影。对本课自注意力，`Q_i=X W_Qi`、`K_i=X W_Ki`、`V_i=X W_Vi`，`A_i=softmax(Q_i K_i^T/sqrt(d_head)+M)`，`Z_i=A_i V_i`，`Y=Concat(Z_1,Z_2) W_O`。`M` 在当前及此前位置为 0、未来位置为负无穷；softmax 始终沿 key 位置计算。头的功能由训练决定，不预先指定某个头专门学习语法或位置。

当前 `D=16,H=2,d_head=D/H=8`。每个头都处理完整的四个位置，且其投影接收 X 的全部 16 维。可以把两头的 Q 权重按列拼成一个 `[16,16]` 矩阵：一次 `nn.Linear(16,16,bias=False)` 产生两头共 16 个 Q 特征，然后拆成两个 8 维头。K/V 各有独立的一层同样处理。这与两个独立 `16->8` 投影在数学上等价，不复制同一组头参数。头数与网络层数不同，两个头在同一层中并行计算。

### 数据与形状

- 沿用 `texts=["我爱机器人","你爱机器人"]`、我=0/爱=1/机=2/器=3/人=4/你=5；`B=2,T=4,D=16,H=2,d_head=8,vocab_size=6`，CPU、float32、种子 42。
- 沿用模块 2 的 `[2,4]` 输入/标签和 `X=sqrt(16)*token_embedding(input_ids)+position_embedding(position_ids)`；X 为 `[2,4,16]`。
- Q/K/V 三个投影均为 `nn.Linear(16,16,bias=False)`，各自输出 `[B,T,16]`；reshape 成 `[B,T,H,8]`，再交换轴 1、2 得到 `[B,H,T,8]`。
- `K.transpose(-2,-1)` 交换最后两个轴，分数与 A 均为 `[B,H,T,T]=[2,2,4,4]`；除以 `sqrt(8)`，使用 `[T,T]` 布尔下三角 mask 广播到所有 batch 和头，沿最后一维 softmax。
- 各头输出 `[B,H,T,8]`；先交换回 `[B,T,H,8]`，再 reshape 合并头为 `[B,T,16]`。不能仅 reshape 来代替换轴。
- 注意力输出投影为 `nn.Linear(16,16,bias=False)`，得到 Y `[B,T,16]`。它混合各头的特征，保留模型宽度。
- 独立词表头为 `nn.Linear(16,6)`，得到 `[B,T,6]`，再展平计算 CE。注意力输出投影和词表头职责不同。

### 接口与完整交付

导入沿用 `math`、`torch`、`from torch import nn`、`from torch.nn import functional as F`。`tensor.transpose(dim0,dim1)` 交换两个轴，不修改数值；负轴从末尾计数。例：`torch.arange(24).reshape(2,3,4).transpose(1,2)` 的形状是 `[2,4,3]`。矩阵乘法 `@` 在最后两维计算，前面的 batch/head 维分别对应，不会把两个头相乘。`reshape` 可用于转置后恢复布局，不要求额外学习 `view/contiguous`。

英文职责注释供用户自行添加；新函数的参数由用户设计，可先用顺序脚本实现：

```text
Encode sequences and combine token and position embeddings.
Project queries, keys, and values for all heads.
Split the feature dimension and move heads before sequence positions.
Compute scaled causal attention independently for each head.
Restore sequence order, merge heads, and project the attention output.
Project to vocabulary logits and compute next-token cross-entropy.
Inspect tensor shapes and per-head attention weights.
```

验收：输出 Q/K/V 的拆头形状、A `[2,2,4,4]`、Y `[2,4,16]`、logits `[2,4,6]` 和有限 CE；每头每行 A 和约为 1、未来权重为 0。显式两头写法可先分别保存 A1/A2 `[2,4,4]`。教师完成官方 SDPA 数值对照、未来扰动检查，以及后续拆头写法的 H=1 对照；不要求新的随机初始化结果等于旧脚本，也不要求无训练时的 loss 下降。

2026-12-02 最新验收：用户已修正负无穷 mask 与 softmax 维度，并补齐注意力输出投影、独立词表头和 CE。教师实际运行最新 `03_multi_head_attention.py`，CPU 输入/标签与形状、全部输出有限值、每头每行权重和、未来权重为零、首位置输出等于本位置 V、未来输入扰动不影响前面 logits 均通过。与官方 SDPA 的拼接输出最大绝对差约 `1.19e-7`，投影后 logits 一致，CE 等于逐位置负 log 目标概率的均值。教师在执行前于内存设种子 42 得 loss=1.7958300114；用户源码未固定种子，独立运行不要求相同数值。当前 X 不乘 sqrt(16) 是合法的缩放选择。教师还用当前同一组权重在内存验证合并投影与显式两头等价；未改用户代码、未反向传播或更新参数、无临时测试文件产物。显式两头当前样本前向验收通过。

2026-12-02 批量版本验收：用户在 [03_multi_head_attention_batched.py](03_multi_head_attention_batched.py) 完成三组合并投影、拆头/转置、按 sqrt(head_dim) 缩放、因果 mask、合并与输出层、CE，并在源码固定种子 42。教师运行实际源码，CPU 形状、有限值、每头行和、未来权重、完整 logits 因果性、官方 SDPA、相同权重下显式两头和手算 CE 对照均通过。loss=1.8685929775，官方 SDPA 最大绝对差约 1.19e-7；另只在内存将 H 改为 1，与同组投影的单头展开计算一致。未改用户源码、未反向传播或更新参数，无临时验证文件产物。模块 3 当前样本前向验收通过，现进入模块 4。

## 模块 2：位置表示与下一 token 监督（当前样本已验收）

目标：将“向量之间怎样汇总”接到“每个位置预测下一个字符”，理解完整的输入与监督合同。本轮只计算一次前向 loss，不要求训练循环或参数更新。

文件：[02_position_and_next_token.py](02_position_and_next_token.py)，由用户实现位置、标签与词表输出；原文件保留。

### 原文与教学取舍

- 原论文 §3.1 的 Decoder 段落描述因果 mask 和目标序列错位，§3.4 描述词表输出，§3.5 描述位置编码。
- 主方案为固定正弦/余弦编码：`PE(pos,2i)=sin(pos/10000^(2i/d_model))`，`PE(pos,2i+1)=cos(pos/10000^(2i/d_model))`。原文也比较了可学习位置 embedding。
- 当前复用熟悉的 `nn.Embedding` 实现可学习绝对位置：`X[b,t]=sqrt(d_model)*E_token[input_ids[b,t]]+E_pos[t]`。这是原文报告过的位置方案之一，不把它称为主实验的正弦方案。
- 缩放解释需结合初始化：Tensor2Tensor 的符号 embedding 实现用标准差 `d_model**-0.5` 初始化，并可乘 `sqrt(d_model)`，使分量标准差回到 1。PyTorch `nn.Embedding` 默认分量标准差为 1；本课直接乘 4 会放大 token 分量，不能照搬“补偿小初始化”或“保证与位置向量平衡”的解释。当前公式保留该固定缩放选择，它不是位置识别的必要条件。参考 [Tensor2Tensor 符号 embedding 源码](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/modalities.py#L423) 与 [PyTorch Embedding](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)。
- 因果 mask 控制可见范围，位置向量提供显式位置特征；不声称无位置编码的因果网络完全没有顺序信息。
- 当前临时在单头输出 8 维后接词表头 `nn.Linear(8,6)`。这是教学小模型；完整 Transformer 的多头输出投影、block 和最终归一化在后续模块补齐。

### 数据、配置与输出

- 文本：`我爱机器人`、`你爱机器人`，每条五个字符。使用用户当前一致词表：我=0、爱=1、机=2、器=3、人=4、你=5，共六种字符。
- 全部 ID 为 `[2,5]` long；输入取每条前四个 ID，目标取每条后四个 ID，二者都是 `[2,4]` long，不能跨样本拼接。
- 输入字符为 `[我,爱,机,器]` / `[你,爱,机,器]`；目标字符均为 `[爱,机,器,人]`。位置 t 的目标是原序列 t+1 的字符，目标不作为同一位置的模型输入。
- `B=2,T=4,d_model=16,d_k=d_v=8,vocab_size=6`，CPU、float32，随机种子 42。
- token embedding 为 `[6,16]`，position embedding 为 `[4,16]`；位置 ID `[0,1,2,3]` 为 long，位置向量 `[4,16]` 可广播到两条输入。
- 相加后的 X 为 `[2,4,16]`，复用因果注意力后 Z 为 `[2,4,8]`，词表头输出 logits `[2,4,6]`。
- 将 logits 整理成 `[8,6]`，目标整理成 `[8]`，交叉熵返回有限标量 loss。CE 接收未经 softmax 的 logits；前面 A 是位置间的权重，这里的六个词表分数用于预测下一个字符。

### 新接口

可复制导入：

```python
import math
import torch
from torch import nn
from torch.nn import functional as F
```

- `torch.arange(T, dtype=torch.long)`：生成 `[0,...,T-1]`，返回 `[T]`；位置 ID 用于查位置表，不是字符 ID。
- `nn.Embedding(4,16)`：输入位置 ID `[4]`，输出位置向量 `[4,16]`；参数与 token embedding 独立。
- `nn.Linear(8,6)`：输入 `[2,4,8]`，输出 `[2,4,6]` 未归一化词表分数。
- `tensor.reshape(-1,6)`：保持元素及顺序，合并前两维；`[2,4,6]` → `[8,6]`。目标 `.reshape(-1)` 为 `[8]`，顺序须一致。
- `F.cross_entropy(logits, targets)`：本课输入 `[8,6]` 浮点分数和 `[8]` long 类别 ID（0–5），返回按八个位置平均的标量 loss；无需先做 softmax。

英文职责注释：

```text
Encode complete sequences and shift inputs and targets.
Combine token embeddings with learned position embeddings.
Apply causal self-attention.
Project attention outputs to vocabulary logits.
Compute the next-token cross-entropy loss.
Inspect decoded pairs, tensor shapes, and the scalar loss.
```

### 验收

1. 打印输入与目标 ID，并解码检查两条输入各四个位置的下一字符对齐。
2. 打印 token/位置向量、X、Z、logits 和 loss 的 shape/dtype；目标值范围在 0–5。
3. loss 为有限标量，且等于逐位置负对数目标概率的平均值；教师在内存中核对。
4. 复用的 mask 仍使未来注意力权重为零；位置表在同一个模型中按位置共享于 batch。

2026-12-02：用户已完成错位标签、正确的 `[4,16]` 可学习位置表及其与 token 向量相加、单头因果注意力、词表头和 CE。教师运行当前源码，CPU 前向形状与有限值通过，展平 logits 为 `[8,6]`、目标为 `[8]`、loss 为标量 `3.3840739727`，与手算逐位置负 log 概率的均值一致；未来注意力为零、未来输入扰动不影响先前输出，官方 SDPA 最大绝对差约 `9.54e-7`。用户已将概率展示的 softmax 从 `dim=-2` 改为 `dim=-1`，教师运行最新源码确认逐行和为 1、loss 不变，模块 2 当前样本前向验收通过。CE 直接使用原始 logits；未反向传播、更新参数或训练，未改用户核心源码，无临时验证文件产物。当前推进模块 3。

加上位置向量只是给模型可用的信息；后续 Q/K/V 投影和损失训练决定如何利用。可学习位置表必须参与 X 的计算，并将其参数交给优化器，才会通过反向传播更新。固定正弦编码不更新自身，但后续模型参数仍训练。随机参数的有限 loss 只验证计算合同，不代表学会文字规律。

## 模块 1：单头因果自注意力（当前样本已验收）

文件：[01_self_attention.py](01_self_attention.py)，由用户实现。当前目标是把计算链路讲清并写对，不训练语言模型。这个模块先处理一次注意力；后面再加位置表示、多个头和完整 block。

直觉：某个位置需要更新自己的表示时，Q 表示它用来匹配信息的特征，K 表示各位置用来被匹配的特征，V 是按匹配权重汇总的信息。Q/K/V 都是输入经过可学习线性投影得到的向量。随机初始化时，不能把注意力权重解释成已经学会了语法或语义。

完整链路：

```text
短文本 → 字符 ID → embedding X
                       ↓
                三个线性投影 Q/K/V
                       ↓
              QKᵀ / √d_k → 因果 mask
                       ↓
                softmax → 权重 A
                       ↓
                   A @ V → 输出
```

### 数据与配置

- 当前输入为 `我爱机器` 和 `你爱机器`，共有五种字符，按字符建立 ID 映射：我=0、爱=1、机=2、器=3、你=4。
- 两条输入分别编码为 `[0,1,2,3]` 和 `[4,1,2,3]`，叠成 `[2,4]` 的 `torch.long` 张量；每行是一条序列，每个字符占一个位置。
- `B=2`，`T=4`，`d_model=16`，`d_k=d_v=8`，设备 `cpu`，浮点张量 `float32`，随机种子 `42`。
- 使用 `nn.Embedding(vocab_size, 16)`；三个独立的 `nn.Linear(16, 8, bias=False)` 生成 Q/K/V。
- 第一模块不加 dropout，便于逐项核验。

| 名称 | shape/dtype | 含义 |
| --- | --- | --- |
| `input_ids` | `[2,4]`，long | 两条字符序列 |
| `X` | `[2,4,16]`，float32 | 输入向量 |
| `Q/K/V` | 各 `[2,4,8]`，float32 | 查询、匹配与汇总特征 |
| `scores` | `[2,4,4]`，float32 | 行是查询位置，列是被读取位置 |
| `allowed` | `[4,4]`，bool | True 表示允许读取；保留对角线的下三角 |
| `weights` | `[2,4,4]`，float32 | 对每一行的键位置归一化 |
| `output` | `[2,4,8]`，float32 | 对 V 加权汇总后的结果 |

核心公式为 `softmax(QKᵀ / sqrt(d_k) + M, dim=-1) @ V`。其中 M 的可见位置为 0，未来位置为负无穷；先遮挡 scores，再做 softmax。

### 完整算法与设计理由

```text
X = Embed(input_ids)                         # [B,T,d_model]
Q = X W_Q; K = X W_K; V = X W_V              # [B,T,d_k] / [B,T,d_v]
S = (Q K^T) / sqrt(d_k)                     # [B,T,T]; transpose only the last two axes
S[i,j] = -infinity for j > i                 # keep the diagonal and earlier positions
A = softmax(S, over key positions)          # [B,T,T]; each row sums to one
Z = A V                                    # [B,T,d_v]
```

- 三个投影参数矩阵在同一层的各个 token 间共享；输入 token 数量改变不要求更改参数形状。推理时参数固定，训练时由 loss 的梯度更新其数值。
- 原论文第 4 页脚注 4 使用独立、零均值、单位方差分量的简化假设：`Var(q·k)=d_k`，点积的标准差随 `sqrt(d_k)` 增长。缩放控制分数的量级，减轻 softmax 过于尖锐、梯度很小的问题；这是设计动机，不要求实际特征严格满足这些假设。
- mask 限定可读取的位置；softmax 按每行的键位置分配权重。三个位置可读取时，只有三个匹配分数相等，权重才各为三分之一。
- A 由 Q、K 和 mask 决定，V 提供汇总内容；固定 Q/K/mask 后替换 V，A 不变，Z 可能变化。
- 第一个查询位置只允许读取自己，故第一行权重为 `[1,0,0,0]`，`Z[:,0,:]` 等于 `V[:,0,:]`。这是当前无 dropout 的注意力算子的性质。
- 论文写 `X W_Q` 时，W_Q 为 `[16,8]`。PyTorch 的 `nn.Linear(16,8,bias=False).weight` 存储为 `[8,16]`，前向使用 `X @ weight.T`，两种写法等价。

### 必要接口

可复制导入：

```python
import math
import torch
from torch import nn
```

| 接口 | 用途、关键参数与返回值 |
| --- | --- |
| `nn.Embedding(V, D)` | 建立 `[V,D]` 的可学习查找表；long IDs `[B,T]` 输入后返回 `[B,T,D]`。例如 `[2,4]` → `[2,4,16]` |
| `nn.Linear(D, d_k, bias=False)` | 只变换最后一维，同一层作用于所有位置；如 `[2,4,16]` → `[2,4,8]` |
| `tensor.transpose(-2,-1)` | 交换最后两轴；K 的 `[2,4,8]` → `[2,8,4]`，保留 batch 轴 |
| `A @ B` | 矩阵乘法；`[2,4,8] @ [2,8,4]` → `[2,4,4]` |
| `torch.tril(tensor)` | 保留对角线和其下方元素；对 bool 全 True 的 `[T,T]` 张量使用，得到允许读取的 mask |
| `scores.masked_fill(mask, value)` | mask 为 True 的位置会被替换；屏蔽未来位置时，应传入“需要屏蔽”的 mask，与 `allowed` 含义相反 |
| `torch.softmax(scores, dim=-1)` | 沿最后一个维度，即键的位置，转为非负且每行和为 1 的权重 |
| `torch.testing.assert_close(actual, expected)` | 检查张量是否在数值容差内接近；通过时无返回输出 |

建议在脚本中使用的英文职责注释如下；实现方式和是否定义函数由用户决定：

```text
Build a character vocabulary and encode two sequences.
Embed token IDs and project Q, K, and V.
Compute scaled attention scores and mask future positions.
Normalize over key positions and aggregate values.
Check tensor shapes, row sums, and causal behavior.
```

### 交付与验收

1. 打印字符与 ID 的映射、两条输入，以及上表各阶段的 shape/dtype；能够从 ID 还原字符。
2. 打印第一条序列的 `[4,4]` 权重矩阵。每行权重和约为 1，上三角未来位置为 0，第一行只允许第一个位置，故首行权重应为 `[1,0,0,0]`。
3. 修改 X 中最后一个位置的向量，用同一组投影层重新计算；前三个位置的输出应保持数值接近。解释这是因果遮挡的结果。
4. 教师检查用户代码后，再用 PyTorch 官方 SDPA 做最小数值对照；不把官方注意力函数当作用户实现。

当前进度（2026-12-02）：用户已在脚本中实现字符编码、Embedding、三个独立投影、缩放点积、循环 mask、softmax 与 V 汇总，并已将曾导致 NaN 的乘法 mask 改为 zeros 初始化与 `S = S + a`。教师重新运行实际源文件：当前 `[2,4]` 样本的 CPU 前向有限值、行和、未来权重为零、首位置输出等于 V、修改最后输入不影响前三个输出均通过，与官方 SDPA 的最大绝对差约 5.96e-8，当前单头练习验收通过。教师另在内存验证布尔下三角 mask 写法，A/Z 与用户循环写法一致；未改用户源码、未保存临时文件。当前先按用户请求学习下面的官方思路，后续进入位置表示与下一 token 监督；尚未进行参数更新或模型训练。

### 对照 PyTorch 官方写法

[官方 SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) 的等价算法示例使用布尔下三角 mask，再通过 `masked_fill` 构造负无穷遮挡。对当前分数直接做同样的替换，可以写成以下对照示例，用户原循环源码仍保留：

```python
S = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.shape[-1])
T = Q.shape[-2]
allowed = torch.ones(T, T, dtype=torch.bool, device=Q.device).tril()
S = S.masked_fill(~allowed, float("-inf"))
A = torch.softmax(S, dim=-1)
Z = A @ V
```

`allowed` 的 True 表示允许读取；`masked_fill` 的 True 表示需要替换，因此取反。`[T,T]` mask 广播到 `[B,T,T]`，不必逐条遍历 batch。此处先解释 mask 和广播，再由用户按理解选择实现。

直接调用官方 SDPA 时，当前 Q/K/V 可从 `[B,T,8]` 增加一个单头维度为 `[B,1,T,8]`，调用 `F.scaled_dot_product_attention(..., is_causal=True, dropout_p=0.0)` 后去掉该头维度。该 API 自动完成缩放、因果遮挡、softmax 与 V 汇总，只返回 Z，不返回 A；教学中保留展开计算便于检查 A。

## 参考来源与取舍

2026-11-30 在线核验，只借鉴设计和接口，不复制整套项目。

| 来源 | 许可和维护情况 | 用途与限制 |
| --- | --- | --- |
| [pytorch/tutorials](https://github.com/pytorch/tutorials) | BSD-3-Clause；约 9.5k stars；默认分支最新提交 2026-11-06 | 以官方 API 为主；较高级的 [Transformer building blocks](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html) 涉及编译等优化，等基础完成再对照 |
| [karpathy/nanochat](https://github.com/karpathy/nanochat) | MIT；约 61k stars；默认分支最新提交 2026-07-03，最近推送 2026-09-07 | 后期对照 GPT 主干、训练和生成；其依赖含 `torch==2.9.1`、kernels、rustbpe 等，不整包装入当前环境 |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | MIT；约 65k stars；README 已声明 deprecated | 历史教学参考，不当作活跃维护项目；不沿用旧技能里的依赖和训练耗时估计 |

第一模块接口：[Embedding](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)、[Linear](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html)、[SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)。模型结构同时参考原始论文 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)，区分后续采用的 GPT 风格实现与论文原始结构。
