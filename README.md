# Transformer 学习

> 阶段收尾（2026-12-15）：用户确认本课程先告一段落，后续直接从[vla-learning交接](../vla-learning/学习交接.md)继续。保留已有成果，暂停24，不在本目录追加新作业。

2026-12-15 当前主线调整：用户要求恢复真实VLA学习与更完整的数据/训练实验，暂停空24_layernorm_and_rmsnorm.py及后续零碎组件作业。模块1–23成果和已有权重保留，本目录作为阅读真实SmolVLA时的按需参考，不要求继续逐项手写新组件。当前唯一下一步与实验边界以[SmolVLA交接](../vla-learning/学习交接.md)顶部为准：先匹配LIBERO spatial0的多episode示范，再完成有限预算微调及微调前后同协议仿真评估；当前恢复的真实CPU样本前向已通过，尚无完整策略训练更新。下方内容是Transformer阶段历史与可复用资料。

更新：2026-12-10。课程目录为 `/home/hatepp/SSD512/transformer`，使用独立 Conda 环境 `transformer-learning`。当前核心目标是理解并亲手实现 Transformer。先做一个能训练、生成文本的小型 decoder-only 语言模型，再补齐原始 encoder–decoder 结构。既有 VLA 练习不作为当前作业。

当前进度：模块1–19按课程记录已检查；标签平滑已介绍。2026-12-14用户主动删除20_label_smoothing.py，认为标签平滑无需长脚本，下次需要时直接作为loss参数加入。尊重删除，不恢复20；历史检测结果只保留历史记录，不据此布置重做。后续辅助训练超参数优先简明解释和直接调用，避免单独展开长实验；核心Transformer机制仍按完整模块教学。模块21唯一任务：空21_rope.py学习RoPE如何使Q/K点积含相对位置，模型06/07及已有权重不改。已读RoFormer§3.2.1–3.2.2 Eq13–16，参考HF Llama当前官方apply_rotary_pos_emb设计；本课固定论文的相邻维配对约定，HF实现采用half-split，不能直接混用维排列。用户实现apply_rope(x,positions)，float32 x[B,H,T,d_head]，positions[T]绝对位置long，当前d_head8偶数，i=0..3，frequency_i=10000^(-2i/8)=[1,.1,.01,.001]，angle=position*frequency；对(x0,x1),(x2,x3),(x4,x5),(x6,x7)各执行二维cos/sin旋转，返回同shape，分别用于Q/K，V不旋转。二维公式a'=a cosφ-b sinφ,b'=a sinφ+b cosφ说明方向改变、长度不变；固定内容下q_m^T k_n=q^T R(n-m)k。主例torch.manual_seed42/x[1,2,4,8]/positions[0,1,2,3]；验收位置0不变、各向量范数不变、整段旋转与按绝对位置逐token旋转拼接一致(1e-5)。固定q=[1..8]、k=[8..1]，分别位置(2,5)/(7,10)点积一致，(2,6)不同。positions逐token不能重置0；不训练、不换旧position_embedding、不声称原12.pt可直接换RoPE。21核心由用户写，文件仍为空；教师仅stdin预检规格可行，未保存任何函数/模型/临时产物。

## 模块 13：观察 cross-attention 如何读取源句（主案例运行已验收，循环解释与PAD附加待完成）

目的：从12的正确预测进一步理解目标各位置如何读取源句。本模块采用用户2026-12-10认可的示例规格：先解释原文/公式与直观问题，再联系06真实返回值、讲新API、列清样本与shape，最后给完整任务和验收。给定完整正确目标前缀做前向观察，与12从BOS自主生成的验收分别记录。

2026-12-10 主案例检查：用户完成编码、两个hook注册和forward，但打印循环内重置block_step，argmax只打印源位置，且最后只移除了最后一个hook。教师沿用三层循环，以enumerate获得block/目标行编号，补充“源位置→encoder_ids中的词表ID→中文字”反查，以及query→目标标签和最大权重打印；保存全部handles并统一移除。未重写模型、训练或注意力核心。实际执行当前13（导入12会复现1500次CPU训练一次），共打印2层×2头×4行=16条。所有A[1,2,4,5]有限、非负、行和1；移除hook后再次同输入forward，logits完全相同，saves仍为2。第一层第一头的BOS→you最大源位置为2、源ID4即“机”、权重0.3512；这不是将“机”当成you的唯一翻译或原因。打印代码已注明助手局部补全。PAD附加尚未运行，无新权重或临时验证产物。

- 用户已实现主体，教师仅局部补打印与hook清理。用importlib导入12，读取model、两侧词表、BOS_ID/EOS_ID/PAD_ID。首次导入会实际执行12的训练一次；它没有保存权重，不能把这种导入描述为直接读取历史模型。之后的检查复用这一个已训练模型。
- 新API register_forward_hook：模块forward结束后调用hook(module,args,output)。在每个model.decoder_blocks里的block.model上注册；其返回(output_projection,A)，所以回调只记录output[1]、返回None。若使用detach，先解释其作用是将记录张量与自动求导图分离；不要修改捕获张量。保留每个handle，完成后全部remove。
- 主案例：src_text="你爱机器人"，source[1,5]；tgt_tokens=[BOS,you,love,robots]，target[1,4]，eval/no_grad执行一次forward。应捕获两层A，每层[1,2,4,5]，共四个4×5头矩阵。
- 列标签为“你/爱/机/器/人”；行同时标输入与预测目标，依次“BOS→you”“you→love”“love→robots”“robots→EOS”。验证每层形状、有限值、非负、行和约1，打印各行沿源维argmax对应的中文字。只观察hook不能改变正常模型输出。
- 附加检查：源“你+4PAD”[1,5]、目标[BOS][1,1]，每层A[1,2,1,5]的PAD key列应为0。注意本模块BOS0/EOS7/PAD8。
- A只是加权V的系数，memory每个位置已经包含上下文；最大权重所在位置不等于完整的词语对齐真值或唯一因果贡献。此前四源BOS对比留作完成主任务后的补充，不同时要求两套主任务。
- 主案例已运行通过；当前关注循环与索引含义，PAD附加尚未实现，不提前宣称附加验收通过。

参考：[原论文第3.2.3节](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[PyTorch forward hook](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)。

## 模块 12：扩大组合数据与首词诊断（协作完成，固定设置运行已验收）

用户于2026-12-10说明借助Antigravity完成。记录为用户与工具协作实现，不声称全部由用户独立编写；具体代写比例未核实，教师本轮未改其源码。

训练9条：我→I、你→you，以及我/你×爱/看×机器人/书八种完整组合中的七种；唯一留出“你爱机器人→you love robots”。词表两侧各9项，BOS=0、EOS=7、PAD=8，与模块11的特殊ID不同。源[9,5]、完整目标[9,5]、错位目标[9,4]、logits[9,4,9]，有效监督标签32；正确使用CE(ignore_index=8)。脚本另探查了“我爱看机器人/我爱看书”，未定义其标准答案，不能计入组合准确率。

2026-12-10 教师直接执行当前12源码：CPU两线程、seed42、SGD(lr=0.05)、1500次更新。源码step1500打印CE=0.001991796（更新前），教师更新后重新前向CE=0.001990109；训练整句匹配9/9，唯一留出整句匹配1/1，输出BOS you love robots EOS，首词p(I)=0.011745、p(you)=0.985035。核对训练配对无重复、留出源句不在训练列表。该运行验收通过，但仅一个种子/一个留出组合；相较11同时改变了数据、学习率和步数，不能把成功原因单独归给数据增加。未保存权重或创建临时模型/脚本/日志，既有正式权重未覆盖。

## 模块 11：拟合与组合泛化的最小对照（已实现，记录训练拟合与留出失败）

目的：把“训练样本预测正确”与“见过片段的新组合也预测正确”区分开，先建立模型实际学到了什么的判断依据。继续用07中的TinyTransformerSeq2Seq，不增加网络结构或token，不改06/07核心。原始随机参数网络没有翻译知识；训练更新embedding、各注意力投影、FFN、归一化与词表头，使监督token概率上升。

后续完成情况：源码已实现，用户此前提供运行结果为训练三句正确、留出“你爱机器人”生成I love robots，未迁移到期望you love robots。本次未重跑11，保留这一历史观察；下面的布置说明是原任务规格。

2026-12-08 教师诊断：直接在内存重新运行当前10的CPU两线程、seed42、SGD0.01、1000更新，loss=0.01634214，实际可训练参数15,735。训练见过“我爱机器人→I love robots”和“你→you”均正确；不更新参数，仅自主生成未见组合，“你爱机器人→I love robots”（期望you love robots），“我→I love robots”（期望I）均失败。不能由此断定具体记忆机制，只能说当前配置没有完成这两条组合迁移。未修改用户模型或保存权重，无临时文件。

本次新实验固定三条训练配对：我→I、你→you、我爱机器人→I love robots；留出唯一组合你爱机器人→you love robots。四条中的所有token都在训练出现，但留出整句与其目标组合不参与训练。

```text
train_input_ids = [[0,6,6,6,6], [5,6,6,6,6], [0,1,2,3,4]]
train_target_full_ids = [[0,1,5,6,6], [0,2,5,6,6], [0,1,3,4,5]]
held_out_source = [[5,1,2,3,4]]
held_out_expected = [0,2,3,4,5]  # 仅比较结果，不参与训练
```

- 11文件为空，核心由用户写。复用10中的词表、完整训练和生成逻辑；导入07模型并显式vocab_size=7/PAD_ID=6，CPU/seed42/SGD0.01/1000更新为固定起点。
- 只对三条训练样本错位目标并计算CE(ignore_index=6)。源[3,5]、目标输入/labels[3,4]、logits[3,4,7]；有效标签数变为8，使用默认有效位置mean，不手写固定除6。
- 训练完成后切eval/no_grad，从BOS逐条生成三条训练源与一条留出源，最多6个新token、遇EOS停。每条打印来源类别、源文字、期望、实际及是否整句匹配；分别报告训练3条与留出1条，不能混成总准确率。
- 验收先看三条训练样本是否拟合（loss下降、自主生成训练样本正确），再看留出组合结果。留出失败也是有效结果，不要求强行调到正确；先保持设置并记录，不能把一次命中称为通用翻译。不要把留出目标喂作生成前缀或参与梯度。
- 本模块尚未实现、训练或生成结果，无新权重。之后再据结果决定扩大配对数据或做条件信息诊断，不提前扩建工程。

原理对应[原论文第3节的条件自回归生成](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。

## 模块 10：完整模型的 padding 集成与训练（局部纠错后当前样本已验收）

目标：复用09中已经验证的attention函数，让真实embedding/投影生成QKV，支持不同长度源句与目标句的一批训练；不再用随机QKV模拟，不另写一套Transformer。

2026-12-08 检查与修正：用户报告打印第二句源ID时KeyError:6，属于PAD编号反查映射缺失；最新源码已临时加“补”:6。教师统一两侧词表的<PAD>=6，打印源文字时过滤PAD；10显式用七类模型。另发现训练/最终CE都漏ignore_index，已补ignore_index=PAD_ID；07 encoder循环每层都读原始x，导致第一层输出被丢弃，实测其所有参数梯度均None。已改为memory=x后逐层memory=encoder_block(memory,source_valid)，保留用户其余核心。附带补齐06三个forward的mask=None默认、Encoder合头16改为实际D、07默认六类以兼容08（10显式传7）。用户将位置表max_len配置为10，本次保留。

修正后直接执行最新10源码：CPU两线程、seed42、SGD0.01、1000次更新，final_loss=0.01634214；主程序输出“我爱机器人→BOS I love robots EOS”“你→BOS you EOS”。教师用同一已训练模型比较源[[5]]与[[5,6,6,6,6]]、同目标前缀[[0,2]]，logits最大差9.536743e-7；两个encoder层参数梯度均有限非零。旧默认六类[2,4,6]接口、06不传mask调用、d_model32前向也通过内存检查。这是当前两条训练样本验收，不是泛化证据。没有保存权重、生成临时模型/测试脚本/日志或缓存；只做本轮明确局部修改。

1. 09：教师已将所有演示放入main保护，导入只提供attention函数，函数核心未动。用户为attention的valid增加默认None语义：None时跳过padding遮挡，因果规则仍由decoder开关独立决定。这样旧06演示调用可继续使用。
2. 06的三个模块：从09导入函数，统一建议别名masked_attention，避免与DecoderBlock内部名为attention的张量冲突。保留各自QKV投影、拆头/合头、输出投影、残差、归一化和FFN，只替换S/mask/softmax/AV这一段。EncoderBlock.forward增加源有效表；CrossAttention.forward增加源有效表；DecoderBlock.forward增加源/目标有效表。新增mask参数默认None，具体参数名/顺序由用户设计并保持调用一致。encoder self使用源valid/非因果，decoder self使用目标valid/因果，cross使用源valid/非因果。
3. 07完整模型：构造时可指定词表大小，默认保持6以兼容08；本次新脚本指定7，两个token embedding和目标词表头都跟随该大小，PAD编号6。D16、位置表长度8、两侧各两层沿用。forward在入口根据input_ids/output_ids分别生成源/目标有效表，各层只接收并传递这些表。encoder容器改为ModuleList并显式循环传源表；decoder循环同时传源/目标表。每层decoder仍读取同一份最终memory，返回原始logits。
4. 10新脚本：保持空文件，由用户写完整训练与生成主流程，可参考08。数据仍为09的src=[[0,1,2,3,4],[5,6,6,6,6]]与完整目标[[0,1,3,4,5],[0,2,5,6,6]]。目标错位得到[2,4]，模型输出[2,4,7]，ignore_index=6的mean CE只平均六个有效标签。CPU、种子42、SGD lr0.01、1000次更新为起点，打印训练和最终loss，分别从BOS生成到EOS，最多6个新token。
5. 验收：真实模型loss有限并下降，先争取低于0.05，两条训练源分别自主生成BOS I love robots EOS与BOS you EOS；用同一模型、同一目标前缀比较源[[5]]和[[5,6,6,6,6]]，目标logits应近似相同。旧08默认六类调用仍可用。测试由教师在用户实现后做，不把随机QKV验收算作已完成真实集成。仅两条训练样本拟合，不宣称泛化。

参考：[原论文图1与第3.2.3节](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[ModuleList](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ModuleList.html)、[ignore_index](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)。

## 模块 9：padding、三种注意力遮挡与目标 loss（独立计算当前样本已验收）

目的：支持同一个batch中不同长度的序列。当前先在独立计算模块验证key padding与causal mask的组合、以及loss忽略PAD；使用随机已拆头Q/K/V，不重写完整模型、位置表、投影层或训练循环。下一模块再将验收后的计算接入已有encoder–decoder。

2026-12-07 早期检查（当时仅encoder）：用户将乘法mask改为masked_fill后，源补PAD、有效表和encoder padding通过；改变被屏蔽源K/V不影响输出，官方SDPA差2.384e-7。随后用户补目标数据、因果开关、cross调用与逐位置CE。

2026-12-07 最新检查：教师实际执行最新源码，encoder/decoder/cross的C/A形状、有限值、PAD列0、目标未来权重0、行和1均通过，官方SDPA差分别为2.384e-7、1.192e-7、3.576e-7。逐位置CE为[[3.7983232,0.9971488,3.6052637,2.4473281],[3.5918028,2.7016268,0,0]]，六个有效标签。教师补查默认ignore_index mean=2.8569155，与逐位置sum/6一致；直接8项mean=2.1426868。另用临时logits反向确认PAD标签对应整行梯度0。用户源码目前只打印逐位置CE，mean比较和梯度检查由教师在内存完成。独立计算当前样本验收通过，未改用户核心、未训练模型或创建临时产物。推进前围绕此结果确认有效标签数量与mean分母，再讲完整模型集成。

数据：两对样本为“我爱机器人→I love robots”和“你→you”。保留原有两侧词表ID，新增PAD=6（EOS仍为5）；源src_ids=[[0,1,2,3,4],[5,6,6,6,6]]为[2,5]，完整目标target_full_ids=[[0,1,3,4,5],[0,2,5,6,6]]为[2,5]。目标错位后输入[2,4]、labels[2,4]，有效标签总数6。

- 用户写一个复用的注意力函数，参数由用户设计。职责：接收Q[B,H,Lq,Dh]、K/V[B,H,Lk,Dh]、key_valid BoolTensor[B,Lk]与是否因果的标志，计算缩放点积、mask、softmax、AV；返回context[B,H,Lq,Dh]与A[B,H,Lq,Lk]。本课自定义key_valid的True表示有效可读取。
- key_valid=对应输入IDs!=6，新增轴成为[B,1,1,Lk]，广播到注意力分数的batch/head/query维度。encoder self与cross使用源key_valid，decoder self使用目标输入key_valid并与下三角allowed取交集。不能给cross套目标下三角。
- 固定B2、H2、Dh8；源Q/K/V各[2,2,5,8]，目标Q/K/V各[2,2,4,8]，种子42、CPU。分别调用同一函数验证encoder self（源QKV，非因果）、decoder self（目标QKV，因果）、cross（目标Q、源KV，非因果）。A预期形状分别[2,2,5,5]、[2,2,4,4]、[2,2,4,5]。
- 注意力只屏蔽PAD所在的key列，不要求PAD query整行归零；本数据每个query始终有至少一个有效key，因此所有A行和仍为1且有限。验收PAD列权重0、目标未来权重0；修改被屏蔽K/V时，真实query输出保持不变。
- 新API参数：F.cross_entropy(...,ignore_index=6)忽略标签等于PAD的位置，默认均值只除以有效标签数6；reduction='none'返回展平后的逐位置loss[8]，恢复[2,4]后，两个PAD标签位置应为0。使用随机logits[2,4,7]，原始分数输入CE；比较默认mean和逐位置loss求和/6。

本文件核心由用户实现，当前独立计算样本已验收。不要将含PAD=6的输入直接送入尚为6类的旧模型；当前验证使用独立随机Q/K/V和7类logits，尚未集成或训练完整带PAD模型。参考：[官方注意力mask](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)、[CE的ignore_index与reduction](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)。

## 模块 8：配对序列训练与生成（当前两条训练样本已验收）

目标：在整条中文源句条件下，根据英文前缀预测下一个目标 token；将整个 encoder–decoder 的参数一起训练，再从 BOS 自回归生成至 EOS。沿用已有 SGD、CE、reshape、argmax、cat、eval/no_grad，不引入新框架。核心训练与生成由用户写，脚本主流程保持直接可读，参考 05_train_and_generate.py。

- 导入 07_encoder_decoder_model.TinyTransformerSeq2Seq；固定 CPU、种子42，建议 SGD(lr=0.1)、全量两样本每步更新、先运行1000次更新，每100次打印 loss，最后打印更新后的 loss。这是教学起点，不是已验证的收敛保证或原论文优化器配置；若未达到验收要求，先检查代码和结果再调整。
- 源数据 src_ids=[[0,1,2,3,4],[5,1,2,3,4]]，保持完整 [2,5]；完整目标 target_full_ids=[[0,1,3,4,5],[0,2,3,4,5]]，即 BOS I/you love robots EOS。两侧词表映射见模块7。
- 只在目标侧错位：target_full_ids[:,:-1] 为目标输入 [2,4]，target_full_ids[:,1:] 为 labels [2,4]。model(src_ids,tgt_input_ids) 返回 [2,4,6]，展平 logits 为 [8,6]，labels 为 [8]，计算 CE。
- 每次更新顺序：清梯度、前向、CE、backward、optimizer.step；一个目标 loss 通过 cross-attention 的 memory 路径更新 encoder，不另设 encoder loss。
- 生成时分别处理每条源句，保持源张量 [1,5]；目标前缀初始化为 [[0]] 即 BOS。model.eval() 与 no_grad 下，每步将该源句和当前目标前缀送入模型，取最后位置 logits 的 argmax，拼到目标前缀；生成 EOS=5 后停止，最多新增6个 token。生成过程不读取 target_full_ids 或 labels。
- 验收目标：loss 明显下降，先争取低于0.05，并且只给源句和 BOS 时，两条源分别生成 BOS I love robots EOS 与 BOS you love robots EOS；同时打印生成 ID 与目标词表解码文本。若没达到，报告实际结果，不自动判定通过。这里只拟合两条训练样本，不能据此声称翻译泛化。

2026-12-07 实际运行记录：教师通过 runpy 执行用户当前源文件，CPU 两线程、源码种子42、SGD(lr=0.01)、1000 次更新。第100次 loss=0.5007221，第1000次脚本打印0.01646074；训练后重新前向的全量 loss=0.01643326，真实前缀下预测 [[1,3,4,5],[2,3,4,5]]。用户主程序只生成第二句，正确得到 BOS you love robots EOS；教师对同一模型补查两句，分别得到 [0,1,3,4,5] 和 [0,2,3,4,5]。这里区分用户脚本的一句生成与教师补查，不能写成用户已经实现两句遍历。

2026-12-07 整理后验收：用户已删除冗余CE，保留整批源输入并逐条生成、打印两句，while前缀长度上限已改为7。教师只补了model.eval()之后的最终loss前向/CE/打印，共5行辅助输出，未改核心训练与生成。再次执行最新实际源码：final_loss=0.01643326，两句由用户主程序分别正确输出BOS I love robots EOS与BOS you love robots EOS。学习率0.01保留，模块8当前样本训练/生成验收通过；只是两条训练样本拟合。权重仅在内存，无新增测试脚本、模型、日志或缓存。下一步为模块9。

参考：[原论文第3节及3.1节](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)。

## 模块 7：完整 encoder–decoder 模型（当前样本前向与输出接口已验收）

目的：将已有 EncoderBlock、DecoderBlock 连成论文图 1 的完整数据流。复用两个文件中的类，不重写注意力；最初创建空文件，现由用户完成核心类 TinyTransformerSeq2Seq。

2026-12-07 第一轮检查：种子42、CPU、eval、无梯度，返回值当时经 softmax，每位置之和约1。改首样本末目标 token 时四位置最大变化 [0,0,0,0.1081003]；改首样本末源 token 时变化约 [0.0119303,0.0300458,0.0328561,0.0373652]。两侧相邻层的参数存储独立，decoder 第二层出现在 state_dict。只发现输出接口问题，随后由用户移除 forward 末尾 softmax，并在主程序单独展示概率。教师复查最新实际类，确认 logits [2,4,6] 有限，范围 [-0.75179565,1.34359407]；对错位目标计算 CE=2.1045258，一次 backward 后所有参数梯度有限，源/目标 embedding、encoder、decoder、词表头各分支梯度均非零。当前样本前向与输出接口验收通过。教师未改核心、未调用 optimizer.step、未保存权重；验证完全在内存，无临时测试产物。下一步见模块8。

- 当前 EncoderBlock 构造函数没有 d_model 参数且内部固定 16，因此整模型先固定 D=16、两头、FFN=64；encoder 与 decoder 各两层，层间参数独立。
- 分别建立源/目标 token embedding、源/目标可学习位置 embedding（位置表长度均取 8），以及目标词表头 Linear(16, 6)。保留既有 token embedding 加位置表示的写法；这是小型教学配置，不宣称逐项复现论文的六层、512 维、正余弦位置和权重共享。
- 新 API 为 nn.ModuleList(modules)：接收模块的可迭代对象，注册子模块，可遍历或索引；不自动执行层间 forward。用列表推导式逐次构造独立 block，不能用同一实例乘 N。每个 decoder 层显式接收同一份最终 encoder memory。
- forward 接收 src_ids: LongTensor[B,S]、tgt_input_ids: LongTensor[B,T]，返回原始 logits: FloatTensor[B,T,6]。先分别加位置，再完整经过各侧堆叠；位置只在堆叠前加一次。memory: [B,S,16]，每层目标隐藏状态 [B,T,16]；不对源序列池化。

教学数据（手工指定 token，不调用真实 tokenizer）：源字符表 我=0、爱=1、机=2、器=3、人=4、你=5；目标词表 <BOS>=0、I=1、you=2、love=3、robots=4、<EOS>=5。两侧 ID 属于各自词表，数值相同不代表语义相同。

```text
src_ids       = [[0,1,2,3,4], [5,1,2,3,4]]  # [2,5]
tgt_input_ids = [[0,1,3,4],   [0,2,3,4]]    # [2,4]
labels        = [[1,3,4,5],   [2,3,4,5]]    # [2,4]，留待下一模块算 CE
```

主程序先只运行上述前向并打印 logits.shape，期望 [2,4,6]。验收检查输出有限、两层参数独立、改变最后一个目标输入不影响前三个位置 logits，以及改变源句可影响目标 logits。随机初始化不要求预测正确。本模块尚未训练、生成或保存新权重。

参考：[原论文图 1 与第 3 节](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[PyTorch ModuleList](https://docs.pytorch.org/docs/2.15/generated/torch.nn.ModuleList.html)。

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

## 模块 6：完整 Post-LN DecoderBlock（已验收）

文件：[06_decoder_block.py](06_decoder_block.py)，用户已实现完整三子层核心。2026-12-06教师检查确认因果self-attention→cross-attention→FFN、三次残差分别加X/U1/U2、三个独立LayerNorm正确；CrossAttention作为子模块登记并正确解包，最终只返回Y。教师仅修正两行：nn.sequential改为nn.Sequential，使FFN可实例化；CrossAttention()改为CrossAttention(d_model=d_model)，使非默认维度传递一致。未重写用户核心，不加整体AI标签。

修正后实际CPU验证输出[2,3,16]有限；同权重官方TransformerDecoderLayer配Post-LN、ReLU、dropout0、相同因果mask，最大输出差2.384e-7。只改最后目标位置单特征，Y各位置最大变化[0,0,.8661016]；改最后memory源位置单特征，变化约[.0248971,.0304265,.0373820]，目标因果性与源依赖通过。d_model=32输出[2,3,32]有限，验证子模块维度传递修复。检查均在内存，未训练、保存临时文件或覆盖正式权重。用户当前文件仅定义类，扰动/官方对照为教师验证，不算用户编写测试。

本模块前向验收通过。下一步组装完整encoder–decoder，包含源/目标embedding与位置、encoder/decoder堆叠、输出词表头；新练习尚未创建，先在下次教学说明全链路与新API后再由用户实现。下方保留本模块教学接口与验收任务。

### 原文、算法与职责

对应原文§3.1、§3.2.3与图1右半部分，沿用Post-LN与ReLU。设X为目标侧隐藏状态、M为完整源memory：

1. U1=LN1(X+MaskedMHA(X))：目标因果self-attention，从已知目标前缀汇总信息。
2. C,A_cross=CrossAttention(U1,M)；U2=LN2(U1+C)：以U1投影Q，以encoder memory投影K/V，读取完整源信息。
3. Y=LN3(U2+FFN(U2))：FFN为16→64→16+ReLU，逐目标位置处理。

三次残差各自加回该子层的输入，即X/U1/U2；三个LayerNorm独立，均归一化最后16维。两个注意力子层的投影参数独立。self-attention有目标T×T下三角mask，cross-attention本轮源完整无padding，无三角mask。memory不会作为新的目标序列替代U1；CrossAttention的输出仍按目标长度组织。

已有04 TransformerBlock包含self-attention和FFN两个子层，不能直接将整个旧block当作第一子层再接cross/FFN，否则会把FFN放到cross之前并重复。本轮在新DecoderBlock中复用04从QKV至attention_projection的因果注意力代码，重新按上述三子层顺序组织。现成CrossAttention作为self属性登记并调用，内部返回(C,A)时解包取C参与残差；DecoderBlock本轮仅返回Y张量，保持明确的后续堆叠接口。

### 数据、shape与实现

- CPU两线程、seed42；D16/H2/head_dim8，FFN隐藏64；无dropout、无padding、无训练。
- X=torch.randn(2,3,16)，memory=torch.randn(2,5,16)，分别代表已带位置表示的目标输入与encoder输出。本轮用随机张量检验接口，不构造token ID/词表、不计算CE，不把随机前向当作翻译能力。
- 目标self-attention Q/K/V均[2,2,3,8]，self权重[2,2,3,3]；cross权重[2,2,3,5]；U1/U2/Y均[2,3,16]。
- __init__登记目标self-attention的三个独立Linear16→16（bias=False）、self输出投影、已有CrossAttention(d_model=16)、三个独立LN16、一个FFN16→64→16（ReLU）。所有层创建一次，在forward调用，不在forward新建层。
- 模型接收X和memory两份输入；方法参数命名由用户设计。保留CrossAttention原返回(C,A)的接口，DecoderBlock最终只返回Y，不改旧04类或06_cross_attention.py接口。
- 可复制导入为math、importlib、torch、torch.nn as nn、torch.nn.functional as F；CrossAttention=importlib.import_module("06_cross_attention").CrossAttention。

### 整个模块的验收

1. 实现DecoderBlock并在main保护内用固定随机输入前向，输出Y[2,3,16]且有限。
2. eval/no_grad用同一模型与同一memory，将最后目标位置一个特征加1；前两个目标输出应保持不变，说明接入cross/FFN后因果性仍成立。
3. 保持目标输入，将最后源memory位置一个特征加1；三个目标输出均有机会变化，本随机样例通常会变，说明decoder确实使用源信息。
4. 代码顺序、三次独立归一化、残差来源与cross解包正确。教师必要时以同权重官方TransformerDecoderLayer（Post-LN、dropout0、ReLU、相同mask）作前向对照，临时检查只在内存。

英文职责注释：

```text
Apply causal self-attention to the target hidden states.
Read encoder memory with cross-attention.
Apply one residual connection and LayerNorm after each sublayer.
Apply the feed-forward network and return target hidden states.
Verify target causality and dependence on source memory.
```

参考：[原论文§3.1、§3.2.3与图1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。用户DecoderBlock已实现并经教师局部修正后验收，历史任务保留。

## 模块 6：多头 CrossAttention 子层（已验收）

文件：[06_cross_attention.py](06_cross_attention.py)，用户已完成Q来自decoder、K/V来自memory、按不同长度拆头、除sqrt(head_dim)、softmax、合并头与输出投影。2026-12-06实际源码CPU验证C[2,3,16]、A[2,2,3,5]有限，行和为1（浮点误差约1.2e-7），同权重官方SDPA后接同一输出投影最大差5.96e-8。

用户主程序打印形状、首样本首头矩阵与行和；教师另在内存补做扰动：仅改最后目标位置单特征，C每位置最大变化[0,0,.0232984]，前两个A行也严格不变；改最后memory源位置单特征，C三位置变化约[.0287709,.0276646,.0237368]。这是教师计算验证，不宣称用户已把两项实验写进源码。无反向、训练、临时磁盘产物或用户核心修改。完整cross子层前向验收通过，现进入上方DecoderBlock。

### 全链路位置与原文

已有 encoder 把完整源句编码为 memory；已有因果 block 能表示目标前缀。本轮实现 decoder 读取 memory 的 cross-attention 子层，后续再把因果self-attention、cross-attention、FFN及三次Post-LN残差组成完整decoder block。对应原文§3.1、§3.2.3与图1：Q来自decoder当前隐藏状态，K/V来自encoder输出。

例如翻译时，目标侧当前位置用Q检索源句各位置的K，并按匹配权重汇总源句的V。与self-attention不同，查询位置和被读取位置可以来自两条不同长度的序列。

### 原理与形状

设decoder_hidden为U[B,T,16]，memory为M[B,S,16]，本轮B=2、T=3、S=5，H=2、head_dim=8。Q=U W_Q；K=M W_K；V=M W_V。三个独立Linear(16,16,bias=False)后，Q按T拆头，K/V按S拆头，得到Q[2,2,3,8]、K/V[2,2,5,8]。

每个样本每头的A=softmax(Q_h K_h^T/sqrt(8),dim=-1)，形状[3,5]。行是目标查询位置，列是源句被读取位置；对最后一维的五个源位置归一化。完整scores/A为[2,2,3,5]，A@V为[2,2,3,8]；换轴并合并各头得[2,3,16]，再经独立Linear(16,16)输出投影得到C[2,3,16]。输出长度跟随查询T，不跟随memory长度S。

本轮源句已完整给定、无padding，cross-attention不加下三角mask；目标侧未来信息由前面的因果self-attention阻断，cross-attention每一目标行只是独立检索完整源memory。self-attention的n×n是查询与被查询位置来自同一序列的特例，cross权重一般为T×S。

### 实现、输入与验收

- 类名建议CrossAttention，输入两份float32张量decoder_hidden[2,3,16]和memory[2,5,16]，返回C[2,3,16]与A[2,2,3,5]。两个输入参数的名字与构造配置由用户设计。
- CPU两线程、seed42；直接使用torch.randn(2,3,16)/torch.randn(2,5,16)作接口输入，分别代表decoder隐藏状态及encoder输出，不表示已训练语义或翻译结果。
- __init__登记Q/K/V三个投影与输出投影；forward中调用这些固定层，Q只投影decoder_hidden，K/V只投影memory。各头维度8，分数除sqrt(8)，softmax最后一维，合并头恢复目标长度3。
- 本文件只实现完整cross-attention子层（含输出投影）；残差、LayerNorm与FFN在下一个decoder block模块接入，不从EncoderBlock复制整个forward后只换输入。
- 打印两输入、输出及A形状、一头完整3×5注意力和每行之和（应为三个1），检查有限值。已知源句无padding，不加任何三角mask。
- 同一模型eval/no_grad下做两项受控实验：①只改decoder_hidden最后位置一个特征，Q只有最后目标行改变，C和A前两个目标位置应不变；②保持decoder_hidden，改变memory最后源位置一个特征，所有目标位置都有机会受影响，本随机样例通常都改变。用clone留住原输入；无需保存测试脚本、权重或输出文件。
- 这是前向实现与信息流验收，不训练、不要求语义对齐，也不把随机attention当成已学到词义。

可复制导入：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
```

英文职责注释：

```text
Project queries from decoder states and keys/values from encoder memory.
Split heads using the target and source lengths separately.
Attend over every source position for each target query.
Merge heads and project the retrieved information.
Compare the effects of changing queries and changing memory.
```

参考：[原论文§3.1、§3.2.3与图1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。用户CrossAttention核心已完成，教师在内存完成两项扰动对照并验收；历史完整任务保留。

## 模块 6 前半：双向 EncoderBlock 与因果 block 对照（已验收）

文件：[06_encoder_block.py](06_encoder_block.py)，用户已实现核心和对照。2026-12-06 教师执行实际源码并在内存补测Y：两类block参数名称和值完全一致，Y [2,4,16]、A [2,2,4,4]、有限值与每行和为1通过。最后位置第0特征加1后，encoder各位置Y最大绝对变化约[0.0489275,0.0688151,0.0959520,0.6897712]，因果block为[0,0,0,0.6897712]；对应A各行变化encoder约[0.0291835,0.0166978,0.0133429,0.0268318]、因果[0,0,0,0.0268318]。encoder上三角允许非零，因果上三角严格为0。用户打印的是A，教师补测确认Y也满足预期。此为随机初始化前向及可见性验证，未训练、未保存权重或临时文件。

2026-12-06 接口修复复验：用户已将04 TransformerBlock和06 EncoderBlock均恢复为仅返回Y，06移除了顶层对照代码、可直接导入。教师用当前类在内存复制参数并做末位置扰动，因果前三位严格不变，encoder首位变化约0.0507913；此次随机初始化顺序与上次不同，不要求变化幅度相同。TinyTransformerLM当前前向返回[2,4,9]有限logits；tiny_transformer.pt与tiny_transformer_validation_best.pt当前键名均已使用multi，严格load_state_dict成功，恢复前向分别为[1,4,6]/[1,4,9]，先前键名/返回值问题已解除。本轮只读验证，未重训、迁移或覆盖用户正式检查点，无临时文件。后续保持多头投影属性名multi，勿凭旧历史记录改回muti。

此前已验证的A行和/可见性保留为历史证据，当前简化后的EncoderBlock接口仅返回Y，不要求为了观察A再次改动已被其他模块依赖的默认返回值。

已完成小型 decoder-only LM 的注意力、多头、位置、Post-LN block、参数更新、源句生成、训练/验证和保存/加载，当前回到原始 encoder–decoder 架构。先理解完整源句如何经 encoder 变成 memory，再学习 decoder 如何用 cross-attention 读取 memory。

### 原文与目的

对应原文 §3、§3.1、§3.2.3 及图 1。原始 encoder 在已知完整源句上使用双向 self-attention，输出每个源位置的上下文表示；decoder 使用因果 self-attention 处理已知目标前缀，并额外通过 encoder–decoder attention 读取 encoder 输出。当前已有的 LM 只有因果 self-attention，没有 encoder 输出及 cross-attention，不等于完整原论文 decoder。

EncoderBlock 本轮保留现有 Post-LN 结构：`U=LN1(X+MHA(X))`，`Y=LN2(U+FFN(U))`，FFN 仍为16→64→16、ReLU，两个独立LN。算法差异是本轮无 padding 的 self-attention 不再屏蔽上三角：`A=softmax(QK^T/sqrt(8),dim=-1)`，`head=A@V`，各头拼接再经输出投影。Q/K/V 仍由同一个 X 通过三个独立投影产生。

完整源句在生成之前已给定，所以 encoder 可以读取右侧源词。不要直接删除现有下一 token LM 的 mask 后继续用原 CE 宣称预测有效；那会把未来目标信息送给预测位置。本轮只验证 encoder 表示接口，不计算 LM loss、不训练。

### 数据、接口与参数

- CPU 两线程、seed42；输入 `X=torch.randn(2,4,16)`，dtype float32，可视为 embedding+位置表示后的示例向量。torch.randn 从标准正态采样，本轮随机向量只是接口检查，不代表文字含义。
- B=2，源序列长度 S=4，D=16，H=2，head_dim=8，FFN隐藏维64，无dropout、无padding。
- 类名 EncoderBlock，构造函数参数由用户设计；接收 X `[B,S,16]`，返回 Y `[B,S,16]` 和各头注意力 A `[B,2,S,S]`，返回A是教学观察接口，不额外增加参数。
- Q/K/V 拆头后 `[2,2,4,8]`，score/A `[2,2,4,4]`，每行概率和为1；上三角允许非零。不要断言每个浮点权重永远严格大于0，只检查当前小随机样例及可见性规则。
- 层定义、属性名和参数形状沿用用户已有 TransformerBlock，方便从现有因果 block 用 load_state_dict 复制同一套参数；只改可见范围并返回A。现有04源码保留，不能把已验证LM的因果mask删掉。

### 完整实现与验收

1. 在空文件实现一个 EncoderBlock，沿用已有 QKV、拆头、缩放、softmax、合并投影、两次残差和Post-LN/FFN。
2. 用 importlib 导入原 TransformerBlock，实例化因果 block 和新 encoder；用 load_state_dict 使参数相同，eval/no_grad 运行固定 X。无需接词表头、生成或加载旧训练权重。
3. 打印输入/输出/A形状、一头的完整4×4注意力矩阵以及行和，确认双向可见范围。
4. 构造 `X_changed=X.clone()`，执行 `X_changed[:,-1,0]+=1.0`，保持前面位置不动。对同一参数分别前向原始/改变后的输入，比较第一位置输出的最大绝对差：因果 block 应保持0（容差1e-6），双向 encoder 在本例通常改变。只改单个特征，避免整向量共同平移与LayerNorm不变性混淆。此为一次受控计算实验，不声称所有权重/扰动下必然变化。
5. 当前只做一个完整 block 的前向对照，后续再接整个 encoder/cross-attention/完整 decoder；不扩展训练或新依赖。

可复制导入：

```python
import math
import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F
```

英文职责注释：

```text
Build an encoder block with bidirectional self-attention.
Return contextual features and per-head attention weights.
Copy the causal block weights for a controlled comparison.
Compare the first output before and after changing the last input.
```

参考：[原论文 §3.1、§3.2.3 与图 1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。本轮双向/因果block及返回接口/当前权重加载已验收，现进入上方cross-attention练习。

## 模块 5：训练集、验证集与最优检查点（已验收）

文件：[05_train_and_validate.py](05_train_and_validate.py)。用户已将训练延长到3000更新，实际每50更新重新评估两项CE，并在验证CE不增时立即保存当前权重。教师执行实际源码并把本次torch.save重定向到TemporaryDirectory，随后严格加载临时最优检查点，验证重新计算的CE与记录一致；原正式权重保持原样，临时目录已自动删除。

实际结果：step50 train/val CE=0.880888/0.846557；step400=0.2146061659/0.2586737275，为50/100/…/3000候选中的最优验证点；step3000=0.1210199371/1.0597918034。训练loss继续下降而验证loss回升，体现当前划分上的过拟合。当前共3000更新、72000训练监督token；无独立测试集，不把验证最优当作独立测试成绩。

教师局部修正：打印由更新前的loss改为已重新计算的train_loss，输出标签“测试集”改“验证集”；best_val_loss保留为.item()得到的float；保存字典补step/val_loss元数据。未改用户模型、反传、优化器或3000步循环。修正后实际运行结果不变，临时保存/重载校验通过；正式已有文件未覆写，新增元数据在用户下一次正式运行时写出。仍未记录step0，本轮教学接受每50步网格作候选，不为初始基线追加工程；不宣称已比较初始模型或未评估轮次。下方保留最初300更新的教学配置，实际验收以本段为准。

### 整体目标与原理

前面已完成参数更新、不同起点覆盖、逐 token 生成和保存/加载。当前引入未参与梯度更新的整句留出集合，区分训练源句拟合与留出组合表现。原文 §6.1/§6.2 与表 3 使用 development set 调参和比较模型；本练习使用教学小语料及普通 CE，不复现论文翻译实验、label smoothing、BLEU 或 checkpoint averaging。

对任意句子集合 D，逐 token 平均损失为 `L_D(theta) = -sum_{s in D}sum_{t=0..3}log p_theta(s[t+1] | s[:t+1]) / (4*len(D))`。训练集用此 loss 的梯度更新参数；验证集在同一模型参数下仅计算这个量，不调用 backward/step。两种 loss 公式相同，样本和用途不同。评估时输入真实前缀，仍受因果 mask 限制；不是用模型自由生成后的前缀求同一项 CE。

训练 loss 下降不保证验证 loss 同步下降。若训练 loss 继续降、验证 loss 回升，提示对当前训练数据的过拟合；不能要求这份小数据在 300 步内一定出现回升。验证集用于选检查点后，不再是最终独立测试集。本轮只做固定的微型组合留出，不代表真实中文能力。

### 固定数据与接口

```python
train_texts = [
    "我爱机器人", "我看机器人",
    "你爱机器人", "你看机器人",
    "他爱机器人", "她看机器人",
]
val_texts = ["他看机器人", "她爱机器人"]
```

先按整句给定划分，再编码和构造输入/目标。不要先对八句抽重叠片段再随机分配，否则同一源句的信息可能横跨两侧。当前两条验证整句不在训练集中，但词表字符都已在训练集出现，且共享很多片段；这是已知字符的组合留出。

词表只从训练文本构建：`tokens = sorted(set("".join(train_texts)))`，再用 enumerate 创建 token_to_id，共 9 个字符；验证沿用同一映射。sorted 只是让编号可复现，编号顺序不影响算法；无需保持旧六字词表的编号，因为本轮新建模型并保存自己的词表。入口一次确认验证字符都存在于训练词表即可，无需每层重复检查。

每句都是五个字符。本轮固定起点，输入 ids[:,:-1]、目标 ids[:,1:]；不再在同轮累加四个起点，使训练/验证统计的 token 数清楚一致。训练 x/y 为 long [6,4]，logits [6,4,9]，flatten 为 [24,9] 与 [24]；验证 x/y 为 long [2,4]，logits [2,4,9]，flatten 为 [8,9] 与 [8]。词表维度使用 vocab_size，不硬编码 6。最大模型输入仍为四个 token，不需要 padding 或修改位置表。

同一前缀“我”在训练数据中既对应下一字“爱”，也对应“看”，所以数据本身并不要求模型为唯一后续分配概率 1；训练 CE 不必降至 0，也不要求生成与每条指定句子全部精确匹配。本轮主要看 CE 与数据流，而非原句生成准确率。

### 配置、实现职责与验收

- CPU 两线程；建模前 seed=42；原架构 D=16/H=2/d_ff=64/两个 Post-LN block，vocab_size=9；全六句为一个训练 batch；SGD lr=0.01，共 300 次更新、7200 个训练监督 token。验证 token 不计入优化预算。
- 开始更新前 step=0 评估一次；每完成 50 次更新评估一次，直到 step=300。每次先 model.eval()，在同一 no_grad 块中分别重新计算完整 train_loss 与 val_loss，打印同一步两个 .item() 数值，确保比较的是同一套参数。
- 更新阶段 model.train()，只对训练 x/y 前向、CE、清梯度、backward、step。每轮仅此一个训练 batch，不复用已经 backward 的旧 logits。评估后下一次更新前恢复 train 模式。
- best_val_loss 初值为 float("inf")。每次包括 step=0 的验证 loss 更小时，立即 torch.save 字典到同目录 `tiny_transformer_validation_best.pt`，包含 model_state_dict、token_to_id、step、val_loss（Python float），更新 best_val_loss 和 best_step。直接落盘，不把会继续跟随参数变化的 state_dict 引用当作独立最佳快照。
- 旧 `tiny_transformer.pt` 为已验收的正式训练产物，保留。新检查点也是本轮正式训练结果，后续保留；不自动扩展早停、学习率调度、绘图或独立测试工程。
- 可复制导入：`import torch`、`import importlib`、`import torch.nn.functional as F`、`from pathlib import Path`。04 的类与 Path(__file__).with_name 沿用已学接口，函数参数由用户设计。
- 交付训练/验证形状、step 0/50/100/150/200/250/300 的 train/val loss、best_step 与 best_val_loss、正式最佳检查点。真实趋势以用户代码运行为准，不预设验证 loss 必须上升或每轮必降。

英文职责注释：

```text
Build one vocabulary from the training texts and reuse it for validation.
Create shifted input and target tensors for the two sentence sets.
Update the model using training data only.
Evaluate both losses at the same model parameters without gradients.
Save the checkpoint with the lowest validation loss.
```

教师仅在内存验证本轮数据和配置可运行：seed=42、300 更新，train/val CE 从约 2.076198/2.083990 降至 0.243722/0.266405；未保存模型或验证脚本，不算用户完成。不同句子高度共享片段、同一前缀存在多种后续，不能据此保证逐句生成全对或真实中文泛化。

参考：[原论文 §6.1、§6.2 与表 3](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)。

## 模块 5：保存训练结果与独立加载生成（已验收）

文件：[05_load_and_generate.py](05_load_and_generate.py)，用户已完成。2026-12-05 教师直接执行独立加载脚本，正式 tiny_transformer.pt 的 30 个参数张量全部恢复一致，模型处于 eval，参数无梯度，五种起始字续写 5/5 正确，未导入训练脚本。另在 BytesIO 中保存/重载并重建模型，同一输入 logits [2,4,6] 最大差为 0；这是内存 roundtrip 一致性检查，不追认对用户原保存瞬间 logits 的观察。正式检查点大小 37965 bytes，本轮大小/修改时间保持不变；未重跑训练、覆盖旧权重或生成临时磁盘产物。下方保留已学接口和实验记录。

### 已验收的不同起点覆盖训练

2026-12-05 教师运行用户最新 `05_context_windows.py`，CPU 两线程、seed=42、SGD lr=0.01、300 次更新。用户一次更新中依次前向四种起点，各自 backward，最后统一 step；每个起点输入为 `all_ids[:,s:-1]`、目标为 `all_ids[:,s+1:]`，T 为 4/3/2/1。每轮使用 8+6+4+2=20 个监督 token，总计 6000 个监督 token、1200 次 backward、300 次参数更新。

实际输出 step 0 的四起点平均 CE=1.8928、step 250=0.0136；源码未另报训练结束后的最终 CE 或训练耗时，不把 step 250 当作最终值。五种生成均正确：我→我爱机器人、你→你爱机器人、爱→爱机器人、机→机器人、器→器人。当前 5/5 是训练源句的起点覆盖检查，尚无独立文本验证。

这是一种有效的梯度累加写法：`zero_grad` 在四个 batch 前，四次 `loss.backward()` 累加梯度，`step` 在四个 batch 后。实际更新使用四个 batch 平均 CE 的和 `L0+L1+L2+L3`；打印的是这个和除以 4。它相当于对四起点平均目标使用学习率 0.04（当前无动量、无权重衰减 SGD），不能说 backward 前已经平均。若要优化目标也取平均，可对每个 loss/4 再 backward；不把这种归一化选择当作当前生成错误。四种长度各自 CE 默认按 token 取均值，所以等起点权重也不等于将全部 20 个 token 直接等权平均。

此前布置的 A 固定起点、B 每步轮换起点，各 300 更新的匹配对照未由当前源文件实现；教师接受当前方案作为覆盖训练模块完成，不宣称已获得该 A/B 对照结果。独立文本划分与验证仍未完成。教师本轮未修改用户核心源码，验证用 python -B 和内存，未保存测试模型、脚本或日志。

### 本轮目标与原理

已完成的链路是字符编码→embedding/位置→两个因果 Post-LN block→词表 logits→CE 更新→逐 token 生成。本轮补上训练结果的持久化：结构代码定义 `f`，训练得到参数 `theta`，推理计算 `logits=f_theta(input_ids)`。保存/加载保持同一结构、参数和词表映射，前向公式不变；这是 PyTorch 工程接口，不是原始 Transformer 论文新增的网络模块。

`model.state_dict()` 返回名称到参数/持久 buffer 的映射，当前可见 `input_embedding.weight [6,16]`、`position_embedding.weight [4,16]`、两个 block 的 Q/K/V 等权重、`logits_projected.weight [6,16]` 等；不包含模型类的 Python 定义或外部词表。保存字典中的 `model_state_dict` 与 `token_to_id`，模型结构仍由 04 的类提供。当前只做推理保存，后续若学习断点续训再补优化器与步数等状态。

### 陌生接口与文件

- 可复制导入：`import torch`、`import importlib`、`from pathlib import Path`。`TinyTransformerLM = importlib.import_module("04_transformer_model").TinyTransformerLM` 沿用既有导入方式。
- `Path(__file__).with_name("tiny_transformer.pt")` 指向当前脚本同目录的检查点；两个脚本位于同一目录，使用同样表达式即可。
- `torch.save(obj, path)` 将字典/张量写入文件；在训练循环结束后保存一次，检查点为本课程正式训练产物，后续保留。
- `torch.load(path, map_location="cpu", weights_only=True)` 返回所保存的字典，张量放在 CPU。此处 weights_only 也支持词表这样的普通字符串/整数容器，不意味着返回值只有一个权重张量。
- 先用保存的词表长度创建相同结构的模型，再 `model.load_state_dict(checkpoint["model_state_dict"])` 装入参数。load_state_dict 接收权重字典，不接收文件路径；默认 strict=True，保留这个默认值。
- 然后 `model.eval()`，在 no_grad 内复用最后位置 logits/argmax/cat 的生成流程。新脚本无 optimizer/backward/训练循环，且不导入会顶层训练的 05 脚本。

### 用户实现与验收

1. 在现有训练脚本完成训练后保存 `tiny_transformer.pt`，字典包含 `model_state_dict` 与 `token_to_id`。
2. 独立脚本只导入 04 模型类，从文件恢复词表和模型，打印一个权重的名称/shape 观察保存内容；不重新手填另一套 token ID。
3. 使用同一模型分别从我/你/爱/机/器生成 4/4/3/2/1 个新字符，解码输出。输入为 long `[1,T]`，输出 logits `[1,T,6]`，最大送入长度仍为 4。
4. 关闭训练脚本后单独运行加载脚本，五条续写与保存前一致。教师按需在内存验证相同输入 logits 的保存/加载一致性，不把一次性验证快照长期写进训练主流程。

英文职责注释：

```text
Save the trained model weights and the exact token mapping.
Rebuild the same model architecture and restore its weights.
Generate the five continuations without running training.
```

参考：[PyTorch 保存与加载模型](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)。

## 模块 5 前半：训练样本拟合与自回归生成（固定起点已验证）

文件：[05_train_and_generate.py](05_train_and_generate.py)，用户已实现 300 次更新和贪心生成。原文件保留，模型通过 importlib 导入 04 的类；04 已加入口保护，导入不再触发额外更新。

### 目标、依据与预算

- 目标是重复训练已有两句话，再从起始字符逐步续写，检查训练样本拟合。当前不做独立文本泛化结论；后续再补独立语料划分、验证和保存重载。
- 原论文 §3 的自回归描述：生成时消费之前生成的 token，作为下一次预测的上下文。本课用贪心策略实现，选择当前最后位置分数最大的字符。数学上 `p(x1,...,x4|x0)=product_t p(x[t+1]|x[0:t])`，本轮 `next_id=argmax_j logits[last_position,j]`。
- 沿用 `我爱机器人`/`你爱机器人` 和词表我=0/爱=1/机=2/器=3/人=4/你=5；输入/目标均 `[2,4]`，D=16/H=2/d_ff=64，两个 Post-LN/ReLU block，位置表长度 4、无 dropout、CPU/float32。
- 在创建模型前设种子 42，SGD lr=0.01，初始预算 300 次更新，每 50 步打印一次本轮 loss。模型和优化器各创建一次，循环内每轮重新前向、计算 CE、backward、step，梯度在每轮开始清理。可用 `torch.set_num_threads(2)` 限制 PyTorch CPU 计算线程，便于小模型运行；不改网络含义。
- 训练结束后对同一批数据重新前向报告最终 loss；记录实际步数和结果，300 步未达到拟合目标时根据 loss/输出诊断，不按次数自动算通过。

### 生成的数据流与新接口

- 将两个起始字符组成 long 张量 `[[0],[5]]`，形状 `[2,1]`。每次以整个当前前缀调用同一训练后模型，logits 为 `[2,T,6]`；取 `logits[:,-1,:]` 得 `[2,6]`，它表示读取整个前缀后预测下一个字符的分数。
- `torch.argmax(scores, dim=-1, keepdim=True)` 返回最大分数所在的类别 ID，dtype long。输入 `[2,6]` 时输出 `[2,1]`；keepdim 保留单个 token 的序列轴。例 `torch.tensor([[0.2,1.4,-0.3]]).argmax(-1,keepdim=True)` 为 `tensor([[1]])`。softmax 不改变大小顺序，贪心可直接在 logits 上选择。
- 用已学的 `torch.cat((prefix_ids,next_ids), dim=1)` 沿序列轴追加，前缀从 `[2,T]` 变成 `[2,T+1]`。这里沿时间轴拼 token，与先前沿特征轴拼头的目的不同。
- 本轮生成恰好四个新字符。模型依次读取长度 1、2、3、4 的前缀，最终返回长度 5 的序列后停止，不向长度 4 的位置表喂五个 token。训练后期望两行分别解码为“我爱机器人”“你爱机器人”。
- `model.train()` 设置训练模式；`model.eval()` 设置评估模式，主要影响 Dropout/BatchNorm 等。本模型没有这些层，因此切换模式本身不会改变数值，但训练与生成按相应模式调用。
- `with torch.no_grad():` 关闭其内部运算的反向图记录，适合最终 loss 评估和生成。eval 设置模块模式，no_grad 控制梯度记录，职责不同。SGD 默认 step 已在 no_grad 语义下执行，04 中额外包裹 step 无害但可省。
- 导入仍为 `math`、`torch`、`from torch import nn`、`from torch.nn import functional as F`。可用词表的反向映射，把每行生成 ID 解码并连接成字符串。新函数的参数由用户设计，可先用顺序脚本完成本轮，无需采样温度、beam search、KV cache 或滑动窗口。

英文职责注释：

```text
Reuse the validated model classes and encode the training sequences.
Create the model and optimizer once, then train for 300 updates.
Report the initial, periodic, and final training losses.
Start from the two prompt tokens and predict one new token at a time.
Append greedy predictions along the sequence dimension.
Decode and report the generated training sentences.
```

2026-12-05 实际源码核对：训练新模型 300 次后，同 batch 最终 CE=0.0476586670。教师对同一训练后模型补测，“我”/“你”均正确续写原句；用户已将生成入口改为“爱”作探查，固定生成四字得到“爱机人机人”。p(机|我爱) 约 0.954274，p(机|爱) 约 0.461377，第一步仍选“机”，后续在未直接训练的短前缀上偏离。固定起点拟合和自回归核心已验证，不把新前缀失败当作实现必然错误或独立文本泛化结论；不同起点的覆盖训练现已由用户实现并验收，见上文。辅助测试与模型仅在内存，无临时文件产物。

参考：[原论文](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)、[argmax](https://docs.pytorch.org/docs/2.15/generated/torch.argmax.html)、[no_grad](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html)、[Module 模式](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)。

## 模块 4 后半：模型封装、堆叠与一次更新（已验收一次更新）

文件：[04_transformer_model.py](04_transformer_model.py)，两个类已由用户实现，核心代码保留。当前算法与 block 顺序保持不变，目标是使同一个模型对象能够被重复调用，并让优化器取得整套参数；本轮只执行一次参数更新，不写长训练循环或保存检查点。

### 模型结构与接口

- 用户实现两个类，建议名称为 `TransformerBlock(nn.Module)` 与 `TinyTransformerLM(nn.Module)`；构造参数由用户自行设计。不要求另外拆出 MHA 类或更多辅助函数。
- Block 内含当前已实现的因果多头注意力、注意力输出投影、两个独立 LayerNorm 和 ReLU FFN。`forward(x)` 接收 `[B,T,16]` float32，返回同形状；不含 embedding、词表头或 loss。
- LM 内含 token embedding `[6,16]`、position embedding `[4,16]`、两个分别创建的 Block、词表头 `Linear(16,6)`。用熟悉的 `nn.Sequential` 顺序堆叠两个 Block，各有自己的参数。`forward(input_ids)` 接收 `[B,T]` long，返回 `[B,T,6]` 原始 logits；数据编码和 CE 在模型外。
- 两个 block 都处理全部 T 个位置，层数不会改变 token 数。沿用当前 Post-LN、ReLU、输入不额外乘 sqrt(D)、无 dropout 的选择；输出投影可沿用当前带 bias 的实现，不为封装改变核心算法。
- 数据仍为 `我爱机器人`/`你爱机器人`，我=0/爱=1/机=2/器=3/人=4/你=5；B=2/T=4/D=16/H=2/d_ff=64，位置表最大长度 4，CPU/float32、种子 42。forward 从输入读取实际 T，可在 1–4 范围调用同一对象。

### 新接口与一次更新

- `nn.Module` 是模型基类。`__init__` 先调用 `super().__init__()`，再把 Linear/Embedding/LayerNorm/子 Block 保存到 `self` 属性；这些子模块的参数会被自动登记。forward 调用已有层完成数据流，不在每次调用时新建层。
- `model(input_ids)` 调用 forward，返回其结果。同一对象的层与参数在多次调用之间保留。`model.parameters()` 返回已登记参数的迭代器，可直接交给优化器。
- `torch.optim.SGD(model.parameters(), lr=0.01)`：本轮用无动量、无权重衰减的默认 SGD 直观理解梯度更新，是教学选择；不声称复现原论文 Adam 训练配置。更新为 `theta <- theta - 0.01 * grad(loss,theta)`。
- `optimizer.zero_grad()` 清理旧梯度，因为 PyTorch 默认累加梯度；`loss.backward()` 计算梯度并写入参与计算的参数的 `.grad`；`optimizer.step()` 使用这些梯度修改参数。反向计算本身不更新权重。
- 顺序为清梯度 -> 模型前向 -> CE -> backward -> step；然后用同一模型和同一批输入重新前向，打印更新前后 loss。`loss.item()` 返回 Python 数值，适合打印；反向仍对原 loss Tensor 调用。
- 导入沿用 `math`、`torch`、`from torch import nn`、`from torch.nn import functional as F`。不添加依赖，不提前引入 ModuleList、训练框架或保存逻辑；已有 Sequential 足够本轮堆叠。

英文职责注释：

```text
Define persistent layers in the constructor.
Compute a causal Post-LN Transformer block in forward.
Embed token IDs, apply two independent blocks, and return vocabulary logits.
Build shifted training inputs and targets outside the model.
Compute cross-entropy, backpropagate, and perform one SGD update.
Recompute and report the loss on the same batch after the update.
```

2026-12-05 两个类的实际源码前向验收：已修正 Block 递归构造、位置 ID 的 batch/时间轴混淆、重复调用整组 blocks 和固定 mask 等问题。教师运行当前类定义，CPU 下 B=1/2、T=1–4 输出形状和有限值、参数登记与同一实例持久化、两个独立 block、完整 logits 因果性均通过；把相同权重接到两个官方 Post-LN TransformerEncoderLayer，logits 最大绝对差约 1.79e-7，手算 CE 一致。教师在实例化前设种子 42 得 loss=1.5537431240；用户源码当前只有类定义，未固定种子、未写数据或优化器流程，独立运行不要求此初始 loss。当前任务为继续在同一文件类定义后由用户补齐既有六字符样本、输入/标签、模型与 SGD(lr=0.01)，清梯度 -> 前向/CE -> backward -> step -> 同一模型同一 batch 新前向/CE，打印前后 loss。教师本次未反向传播或更新参数，未改用户核心源码，验证均在内存完成，无临时文件产物。

2026-12-05 一次更新实际源码验收：用户已补齐六字符数据、seed=42、模型与 SGD(lr=0.01)、CE/backward/step 和同 batch 新前向。教师执行实际源文件，并仅在内存检查步前后参数与梯度，确认恰好一步、30 个参数张量梯度均有限且张量发生变化、变化符合 SGD 公式。loss 从 1.5537431240 降至 1.5141146183。输入 embedding 的“人”行本轮梯度为 0，输出词表头对应“人”的权重行梯度范数约 0.71438，可作为基于实际数据的理解检查。zero_grad 在前向之后但 backward 之前仍有效；外层 no_grad 包裹默认 SGD.step 无害但多余，进入循环后可将清梯度放每轮开始、no_grad 用于评估/生成。用户核心源码未改，检查快照未写入正式源码或磁盘，无临时文件产物。模块 4 当前样本的一次 CPU 参数更新验收通过；这不代表独立文本泛化。当前进入模块 5。

参考：[Module](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)、[SGD](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html)、[官方优化器教学](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)。

## 模块 4 前半：Transformer block（当前样本已验收）

文件：[04_transformer_block.py](04_transformer_block.py)，由用户实现的完整顺序脚本 block，原文件保留。其前向已验收，下一步转入上方模型封装与一次参数更新。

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

2026-12-03 实际源码验收：用户已正确实现两次残差、Post-LN、16->64->16 的 ReLU FFN 和词表输出。教师运行 CPU 前向，X/MHA/U1/U2/Y 均 `[2,4,16]` 且有限，FFN 中间层 `[2,4,64]`，logits `[2,4,6]`，CE=1.8680287599563599，与手算一致。教师将相同权重复制到官方 `TransformerEncoderLayer`，使用相同因果 mask、Post-LN、ReLU 和 dropout=0，对照 block 输出最大绝对差约 2.38e-7，完整 logits 因果性通过。源文件中 norm1/norm2 有一组被后续同名定义覆盖的冗余初始化，封装时保留一组即可；当前输出投影带 bias 有效，不要求改为无 bias。未改用户核心源码、未反向传播或更新参数，验证仅在内存完成，无临时文件产物。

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
