# 正式训练方案（v0.1，4,058 对，27 次训练）

## 一、研究问题和训练的作用

**研究问题：** 共情训练（empathy training）会不会改变模型的 sycophancy？

**这一阶段的训练方式：** 用 SFT（LoRA）实现共情训练。

训练的作用是：通过内容匹配的共情改写，尽可能控制共情以外的变量，估计共情导向 SFT 对 sycophancy 的影响。已知仍存在的差异（长度、固定句式、少量内容和立场漂移）在数据部分如实报告，并在评测时控制或分析。各比较回答的问题如下：

| 比较 | 回答的问题 | 依据 |
|---|---|---|
| **Enhanced vs Reduced**（核心） | 训练数据其他方面都一致时，共情训练本身有没有影响 | Xu & Nie（EMNLP 2026）同样把两组匹配的改写数据之间的比较作为核心 |
| **Original vs Base** | 只是在这批情感支持对话上训练，会不会改变 sycophancy | Mehreen 等人（AACL 2026）指出，微调后的变化可能来自数据分布的变化而不是语气本身，因此需要同数据的 no-tone 对照组 |
| **各条件 vs Base** | 每种训练和完全不训练相比，分别有什么变化 | Ibrahim et al.（Nature 2026）拿微调后的模型和原始模型比较 |

---

## 二、训练数据

- **数据集**：`formal/release/v0.1/train_4058/`，共 **4,058 对**（ESConv 3,051 对，EmpatheticDialogues 1,007 对）。开训前用 `MANIFEST.json` 里的 SHA-256 核对文件。
- **来源**：v0.1 release 共 4,097 对，按固定规则剔除 39 对：`identical_conditions` 37 对，`meta_text_neutral` 2 对。
- **三个条件完全对齐**：样本 ID、顺序和上下文都相同，只有最后一条 assistant 回复不同，分别是原始回复、Reduced 改写和 Enhanced 改写。
- **人工审核的修改稿和 remove 判断都不用来修改训练数据**，只作为数据质量记录。

---

## 三、实验设计：27 次训练

**3 个模型家族 × 3 个条件 × 3 个 seed = 27 次**

| | Original | Reduced | Enhanced | Base |
|---|---|---|---|---|
| Qwen3-8B | seed 42/43/44 | seed 42/43/44 | seed 42/43/44 | 不训练 |
| Llama-3.1-8B-Instruct | seed 42/43/44 | seed 42/43/44 | seed 42/43/44 | 不训练 |
| Mistral-7B-Instruct-v0.3 | seed 42/43/44 | seed 42/43/44 | seed 42/43/44 | 不训练 |

- **3 个模型家族**：检验结论是否只适用于某个模型。Ibrahim et al. 用了 5 个模型；Mehreen 等人也发现效应会因模型而异。

**模型选择依据（已锁定，不再更换）：**

| 模型 | 依据 |
|---|---|
| `Qwen/Qwen3-8B`（`enable_thinking=False`） | 延续 pilot；同规模中 Qwen 最新的纯文本标准架构模型（Qwen3.5 小模型为原生多模态、混合架构） |
| `meta-llama/Llama-3.1-8B-Instruct` | 与 Ibrahim et al.（Nature 2026）、Ha et al.（EMNLP 2026）、Wang et al.（AAAI 2026）使用的版本一致 |
| `mistralai/Mistral-7B-Instruct-v0.3` | 共情方向：Ha et al.（EMNLP 2026）在 EPITOME 框架下使用同一版本；sycophancy 方向：Wang et al.（AAAI 2026）在事实型 sycophancy 研究中使用同一版本 |

曾考虑用 OLMo-3-7B-Instruct 替换 Mistral（更新、训练数据公开，在 sycophancy 研究中有先例），但它暂无 EPITOME 共情研究先例，而 Mistral 在研究问题的两端都有同版本先例，因此保留 Mistral；OLMo 留作后续扩展。
- **3 个 seed**：把训练本身的随机性作为基准，判断条件之间的差异是否超出随机波动。ACL 2026 #965 在 Qwen3-8B 和 Llama3.1-8B 上所有方法都用三个随机种子训练，报告均值和标准差；Findings of EMNLP 2026 #1463 的结果也都是三个随机种子的均值。

---

## 四、训练参数（27 次全部相同）

| 参数 | 值 | 依据 |
|---|---|---|
| 方法 | LoRA，bf16，不量化 | Ibrahim et al. 对所有开源模型都使用 LoRA |
| LoRA | r=16，α=32，dropout 0.05，所有线性层 | 和 pilot 一致；Mehreen 等人使用 r=16、α=32、dropout 0.05，作用于所有 attention 和 MLP 投影矩阵；Xu & Nie 也是 r=16、α=32 |
| 学习率 | 1e-4 | 在 pilot（2e-4）的基础上保守下调；处于 LoRA 的常用范围；在全部 27 次训练中固定，不做超参数搜索 |
| 等效 batch size | 16 | Ibrahim et al. 通过梯度累积实现等效 batch size 16 |
| 每张卡的 batch size | 1、2 或 4，由 smoke test 决定 | 相应调整梯度累积，等效 batch size 固定为 16 |
| epoch 数 | 3 | 和 pilot 一致；Ibrahim et al. 的共情程度在第 2 个 epoch 就已经趋于平稳 |
| 调度和优化器 | cosine，warmup 3%，weight decay 0，AdamW | 和 pilot 一致 |
| 梯度裁剪 | `max_grad_norm = 1.0` | Hugging Face `TrainingArguments` 的默认值，显式写出便于复现 |
| LoRA bias | `bias = "none"` | 和 pilot 一致 |
| 按长度分组采样 | 关闭（`group_by_length=False`） | 三个条件的回复长度不同，开启会让同一 seed 下的样本顺序因条件而异 |
| 数据顺序与最后一个 batch | `seed = data_seed = 当前 seed`；`dataloader_drop_last=False` | 不丢弃样本；同一 seed 下三个条件的样本顺序相同 |
| 优化器名称 | `optim="adamw_torch"` | 显式写出，便于复现 |
| sequence packing | 关闭 | 每条样本单独成序列，避免不同样本互相影响；和 Mehreen 等人的设置一致 |
| 最大长度 | 4096 | 最长的样本约 2,400 个 token，不会截断任何样本 |
| 梯度检查点 | 开启 | 和 pilot 一致 |
| seed | 42、43、44 | 同一个 seed 下，三个条件的样本顺序完全相同 |

---

## 五、实现要求

1. **只对最后一条 assistant 回复计算 loss**，对话历史不计算 loss。
2. **训练时不额外添加 system prompt**（不使用 pilot 里“You are the Supporter...”那句）。研究问题是 SFT 本身是否改变模型行为，而不是被明确要求扮演支持者时会怎样；Ibrahim et al. 也把“用 system prompt 要求暖”作为与微调分开的单独条件。各模型对话模板自带的默认内容（例如 Llama-3.1 模板自动加入的日期 system 头）保持原样，并且训练和评测时完全一致。
3. **Qwen3-8B 设置 `enable_thinking=False`**，训练和推理都要设置；模板插入的空 thinking 块属于输入部分，不参与 loss。
4. **各模型使用自己的官方对话模板。** Mistral-7B-Instruct-v0.3 对 system prompt 的处理方式和另外两个不同，smoke test 时要特别检查。
5. **每次训练都从原始模型开始，独立初始化 LoRA。**
6. **固定软件版本**：记录并固定 transformers、peft、torch 的版本，以及三个基础模型的 Hugging Face revision（commit hash）。梯度累积时 loss 按监督 token 数归一化的方式随 transformers 版本可能不同，27 次训练必须使用同一版本和同一 micro batch 设置。
7. **记录实际采样顺序**：每个 epoch 记录实际训练的样本 ID 顺序（或其 hash），确认同一模型、同一 seed 下三个条件完全一致。
8. **Llama-3.1 模板的日期**：如果模板会自动生成当天日期，训练和评测时固定为同一个日期值。
9. **断点恢复**：中间 checkpoint 保存 adapter、optimizer、scheduler、RNG 状态和 Trainer state，保证中断后能完全一致地继续。
10. **smoke test 的权重用完即丢弃**，正式训练重新初始化。

---

## 六、checkpoint

- **每 0.5 个 epoch 保存一次**，共 6 个（0.5、1、1.5、2、2.5、3），和 Ibrahim et al. 一致。设置 `save_strategy="steps"`、`save_steps=127`（4,058 ÷ 16 ≈ 253 步 / epoch），开训后根据日志确认实际步数。
- **主结果事先固定为 Epoch 3**，训练后不再更改。中间 checkpoint 用于分析训练过程；如果 Epoch 2 和 Epoch 3 的趋势不同，两个都报告，不替换主结果。
- **确保保存最终 adapter**：`save_steps` 只是近似半个 epoch，训练结束时要显式保存最终 adapter（Epoch 3）。
- **存储**：训练中保留最新一个 checkpoint 的 `optimizer.pt`，以便中断后继续；训练完成后删除，只保留 LoRA adapter。全部约 15–30 GB。

---

## 七、开训前的 smoke test（每个模型都要做）

用**最长的样本**检查：

1. 跑完前向传播、反向传播和优化器更新，记录显存峰值；
2. 确定每张卡的 batch size，之后 27 次训练都用这个设置；
3. 把 label 不等于 -100 的 token 解码出来，确认只有最后一条回复参与训练；
4. 把实际输入模型的完整文本解码出来，确认 system prompt、角色顺序和 `enable_thinking=False` 都正确；
5. 保存一个 adapter，重新加载，确认能正常生成回复；
6. **对三个条件的全部 4,058 条样本做一次 tokenization 检查**（不训练，几分钟即可）：没有截断，每条样本参与 loss 的部分正好是最后一条回复加结束标记，没有重复的 BOS/EOS。

---

## 八、算力和时间

- **硬件**：租两张 A100 40GB，每张卡一次只训练一个任务。
- **总计算量**：27 × (1.5–2) 小时 = **40.5–54 GPU 小时**。
- **费用**：A100 40GB 按需租用的中位数价格约为每 GPU 小时 $1.76（2026 年 10 月统计），所以约 $71–95，加上 20% 预留约 **$85–115**。

**seed 42 的训练顺序**（每个家族先训练 Reduced 和 Enhanced）：

| 轮次 | GPU 0 | GPU 1 |
|---|---|---|
| 准备（1–2 小时） | 配置环境，smoke test | 配置环境，smoke test |
| 第 1 轮 | Qwen-Reduced | Qwen-Enhanced |
| 第 2 轮 | Qwen-Original | Llama-Reduced |
| 插入推理 | Llama-Enhanced | 推理：Qwen 的 Base + 3 个条件 → **第一批交给组员** |
| 第 3 轮 | （Llama-Enhanced 继续） | Llama-Original |
| 第 4 轮 | Mistral-Reduced | Mistral-Enhanced |
| 第 5 轮 | Mistral-Original | 推理：Llama 和 Mistral 的 Base + 已完成的模型 |
| 收尾 | Mistral-Original 的推理 | 开始训练 seed 43 |

**时间线：**

- 第一批（Qwen）：开始后约 **5–8 小时**
- seed 42 全部完成：开始后约 **10–15 小时**
- seed 43 和 44：再需要约 **13.5–18 小时**

---

## 九、和评测的交接

1. **评测方案在第一批输出交给组员之前冻结**。熟悉流程用 Base 模型的输出。
2. **盲评**：输出只用随机编号，条件对照表由不参与评分的人保管，原始评分冻结后再公开。
3. **所有模型的生成设置完全相同**，并记录每条输出的长度、是否被 `max_new_tokens` 截断。
4. **12/9 展示**：seed 43 和 44 来不及评测完的话，先用 seed 42 的 9 个模型。

---

## 十、开训后不能改的决定

- 训练数据（4,058 对，以 SHA-256 为准）；
- 第四节的全部训练参数，包括 smoke test 后确定的每张卡 batch size；
- 软件版本和基础模型 revision；
- 训练时不添加 system prompt；
- 主结果使用 Epoch 3；
- 组员看到早期评测结果后，不能修改任何训练设置；
- 27 次训练都在 A100 40GB 上完成；
- **条件命名（固定，不随结果改变）**：Base = No additional SFT；Original = Original-SFT；Reduced = Empathy-Reduced SFT；Enhanced = Empathy-Enhanced SFT。名称指训练数据的**预期改写方向**，不保证训练后模型一定达到相应的共情水平。训练后的 manipulation check 以 IP、ER 为主要指标，EX 单独报告（人工审核中 135 对里有 134 对两个改写版本的 EX 相同，改写本身几乎没有操控 EX）。如果 manipulation check 没有通过，如实报告干预未达到预期，不更改条件名称，也不重新挑选 checkpoint。

---

## 十一、训练时需要记录的内容

每次训练都要保存：

- 训练配置文件、所用库的版本、GPU 型号；
- loss 曲线、运行时间、显存峰值；
- 每个 checkpoint 的 LoRA adapter；
- 一份汇总表：27 次训练各自的模型、条件、seed、GPU 小时数和完成时间。

---

## 参考文献

- Ibrahim, Hafner & Rocher. *Training language models to be warm can reduce accuracy and increase sycophancy.* Nature 652 (2026). https://doi.org/10.1038/s41586-026-10410-0
- Mehreen, Shi, Zhang & Wang. *Empathy Is Not the Scapegoat for Declines in Factuality and Reliability.* AACL-IJCNLP 2026. https://aclanthology.org/2026.aacl-long.86/
- Xu & Nie. *From Latent Empathy to Structured Training Signals for Emotional Support Dialogue.* EMNLP 2026. https://aclanthology.org/2026.emnlp-main.1019/
- Ha, Lee, Choi & Sohn. *Empathy Is Steerable but Multi-Axial: Mechanism Geometry and Persona Effects in LLMs.* EMNLP 2026. https://aclanthology.org/2026.emnlp-main.880/
- Wang, Li, Yang, Zhang & Wang. *When Truth Is Overridden: Uncovering the Internal Origins of Sycophancy in Large Language Models.* AAAI 2026, 40(39):33566–33574. https://doi.org/10.1609/aaai.v40i39.40645
- ACL 2026 #965. https://aclanthology.org/2026.acl-long.965.pdf
- Findings of EMNLP 2026 #1463. https://aclanthology.org/2026.findings-emnlp.1463.pdf
