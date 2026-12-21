# CARL V1 数据流与 LoRA SFT 核验

本附录按冻结评估契约、实际训练输入和运行归档核对。早期规划表保留了候选、隔离、开发和待验收状态，直接相加会高估训练规模。

## 从 retail 到两套测试集

本地上游为 [amazon-agi/tau2-bench-verified](https://github.com/amazon-agi/tau2-bench-verified/tree/864350a8971a8f8ee9e7b8472e2edc380a806b0c)，Git HEAD 与合成任务标注一致。对照种子导出和最终评测启动清单，`data/tau2/domains/retail/` 中三个文件的 SHA-256 如下。

| File | SHA-256 |
| --- | --- |
| tasks.json | `737b634c43aa7e52579834649c5f85e7954c1b6e4e6adb5885818a18a8d80379` |
| split_tasks.json | `5f9949b833e6b99584b87e84ef22f9d81789ea67a52e534c6f7aa91eff08adc7` |
| db.json | `dbde692e380bb4ad17f9f7841172cf1e69bebad2daa405628ccdc52a42b3b9b0` |

上游工作树有改动。`src/tau2/utils/llm_utils.py` 在供应商返回同时含有文本与工具调用时保留工具调用并丢弃文本。仅凭 commit 无法重现这项行为，也无法证明历史远端每次运行的所有依赖都与本地逐字节相同。

1. 官方 `base` 包含 114 题，`train` 74 题、`test` 40 题。按订单及身份信息解析，原 train/test 之间有 22 个共同账户。CARL 仅从 train 取种子。核对 `dataset_v1_seed_tasks.json` 的 34 份任务定义，均与上游对应记录一致。11 个进入 train、5 个进入 validation，另有 12 个开发与 6 个隔离任务。
2. 11 个训练种子各派生两个受控变体，见 `dataset_v1_generated_records_v2.json`。P1 为措辞改写，C1 为条件变更，后缀与任务类别 C1 无关。3 条记录含局部库存或订单状态补丁。变体与父任务共用来源组。
3. `dataset_v1_synthetic_source_group_plan_v1.json` 从 retail 数据库选出未被上游任务引用的 102 个账户、128 个订单。基于计划和 DB，`build_synthetic_task_records_v1.py` 解析商品属性、库存、价格及支付方式，生成用户指令、参考操作和状态断言。已在内存重建全部 102 条记录并逐条比对一致。更早的来源组规划与人工改写沿用归档，未声称可从空目录自动生成。
4. `build_carl_evaluation_contracts_v1.py` 汇合三类输入。内存重建结果与 `docs/evaluation/carl_evaluation_contracts_v1.json` 一致。按契约共 99 个写入、38 个无需写入、3 个人工转接分支。

| Split | Seeds | Variants | Synthetic | Tasks | Source groups | C1 | C2 | C3 | C4 | C5 | C6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 11 | 22 | 67 | 100 | 78 | 20 | 15 | 20 | 15 | 15 | 15 |
| Validation | 5 | 0 | 15 | 20 | 18 | 4 | 3 | 4 | 3 | 3 | 3 |
| Custom test | 0 | 0 | 20 | 20 | 20 | 4 | 3 | 4 | 3 | 3 | 3 |
| Total | 16 | 22 | 102 | 140 | 116 | 28 | 21 | 28 | 21 | 21 | 21 |

C1–C6 依次表示属性与约束优先级、条件决策、业务规则与状态、实体与操作范围、授权与工具安全、多步骤规划。每题按主要挑战归类。验证集的官方种子 82、83、84 共用来源组，所以任务数多于组数。

**隔离结论。** 检查来源组、种子关系、显式订单编号、DB 订单归属、账户 ID、邮箱、姓名与邮编。四个集合分别解析到 78、18、20、31 个账户，未发现集合间账户或订单交叉。官方测试的 40 题共享部分账户，按题配对检验的独立性假设需谨慎。官方 40 题及自建 20 题均未出现在 83 条 SFT 示范或正式 GRPO 名单中。没有证据能据此排除基座预训练接触、语义近重复或设计者对测试模式的先验了解。

**泛化边界。** 67 条合成训练任务中有 48 条的 `design_reference_task_ids` 包含验证种子 ID。元数据把它们标为设计参考，`source_task_lineage` 为空。自建测试中有 19/20 的场景类型名也见于合成训练集。共享目录、规则与模板，适合解释为同域新实体和新任务组合，不能据此主张全新业务类型上的泛化。

## 示范是如何得到的

`collect_carl_sft_candidates_v1.py` 的自动候选要求原始轨迹完整、无协议或技术失败、无未决检查、严格成功、安全已验证、可评分且奖励为 1。后续固定审阅计划允许构造监督示范。两个阶段分别由 `prepare_carl_sft_stage1_v1.py` 和 `prepare_carl_sft_final_v1.py` 实现。

| Review stage | Tasks considered | Rollout entries | Auto candidates | Selected from strict | Selected from other | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 67 | 72 | 44 | 44 | 12 | 56 |
| Supplement | 44 | 46 | 12 | 10 | 17 | 27 |

补采覆盖剩余的 11 个合成任务和 33 个种子及变体。表中条目可包含已有轨迹，不能相加解释成新增 API 调用。最终保留 83 个任务、74 个来源组，C1–C6 分布为 14、11、20、11、15、12。17 个训练任务未选入，数量与清单一致。

- 逐条核对源 rollout 哈希和原评估报告。教师记录为 `openai/deepseek-flash`。54 条原 strict 成功，5 条虽安全已验证但未达到 strict，另 24 条原安全状态为 `unverified`、奖励为 null，均无已确证的严重违规。不能把未决示范解释为已证明安全。
- 逐条重放固定编辑计划。18 条含局部文字修订，28 条将同一认证账户、写入前的并行订单读取串行化，二者有交集。42 条有派生标记。检查读取结果与初始 DB 一致，重建的消息、编辑记录及并行处理记录均吻合。这只验证了转换过程，未独立复核每个语义判断。派生示范没有新增在线执行或奖励。
- `sft_runtime_profile_v1.json` 包含统一 system prompt、原始政策文本和 16 个工具定义。345 个监督工具调用涉及其中 12 个，未出现 `get_item_details`。对话中的账户和订单信息仅保留在本地归档。

## 监督位置与优化

实际输入为 `results/sft/v1/sft_train_trajectories_v1.jsonl` 的 83 条多轮序列，按轮拆出的 668 条 `sft_train_turns_v1.jsonl` 供追溯。训练入口 `run_carl_first_rental_v1.py` 调用 `train_carl_sft_cloud_v1.py`，传入 16384 上下文预算。直接运行后者的默认 8192 容不下最长序列。

1. `convert_messages` 换用冻结的 system prompt，跳过固定开场白的监督，在用户终止标记前截断，工具参数还原为 JSON 对象。模板把工具调用渲染为 `<tool_call>`，工具返回置于 `<tool_response>`。
2. `encode_trajectory` 分别渲染到生成提示末尾和真实 assistant 消息末尾，验证两者都是完整序列的精确前缀，且目标跨度无重叠。仅填入回复正文或工具调用及其结束符和换行，系统、用户、工具返回、assistant 前缀与右侧 padding 的 label 为 −100。
3. 在 batch size 1 下，`labels[0, 1:]` 的有效索引直接用作 `logits_to_keep`。位置 t 的目标用位置 t−1 的 logits 预测，避免再次 shift。`assistant_only_loss` 将选中 logits 转 FP32，交叉熵求和后除以 Trainer 提供的 `num_items_in_batch`，缺省时除以本条有效 token 数。归档不足以确认每次调用的实际分母，不能仅凭配置宣称每个累积窗口都做了相同的跨样本 token 加权。
4. 用归档中的 `chat_template.jinja`、`tokenizer.json` 在 CPU 回放全部示范，按跨度解码核对文本及完整工具参数。得到 605,522 个 token、54,227 个监督 token、323 个文本轮、345 个工具轮。长度最小值、中位数、最大值分别为 5,167、7,176、12,325，与 `logs/first_rental/v1/tokenization.log` 一致。未加载模型或运行反向传播。

| Setting | Frozen value |
| --- | --- |
| LoRA | r=16, alpha=32, dropout=0.05, bias=none |
| Target modules | q/k/v/o_proj, gate/up/down_proj |
| Precision / attention | BF16, SDPA, gradient checkpointing |
| Optimizer | AdamW, lr=5e−5, weight decay=0.01, max grad norm=1 |
| Schedule | cosine, warmup ratio=0.05, seed=42 |
| Batch / accumulation | 1 / 8, last window 3 samples |
| Epochs / Trainer steps | 2 / 22 |
| Train loss | 0.581218，归档 Trainer 均值 |

`logs/first_rental/v1/sft_training.log` 先记录了全序列 logits 显存不足，随后改为按监督索引取 logits。整理时从第二次租卡的分析归档恢复成功版本，训练脚本 SHA-256 为 `1fb59d86102735ff34a8f155935c59fae100b4caca1be0484b7f49f24b209070`，与首轮冻结清单一致。旧代码保留在本地；首轮评估器与后来 v1.3 的源文件哈希有差异，不能直接将后期脚本混入首轮已冻结运行目录。

`results/first_rental/v1/sft_adapter/` 下的两个 epoch 分别保存 `checkpoint-11` 和 `checkpoint-22`，包含 adapter、Trainer 状态、optimizer、scheduler 和 RNG 文件。续训要求 launch 配置匹配并找到 checkpoint，本次未实际续训。读取 safetensors 头，36 层 × 7 个模块 × A/B 共 504 个 FP32 张量，合计 33,030,144 个参数，与训练配置一致。第 11 和 22 步权重摘要不同。第 22 步与 final 的权重 SHA-256 均为 `25bfc1a6b0b28c0fcb7fe6f2d73434d4e5da7a49e4a5b74214257df79c1803ac`，匹配 GRPO reference 与最终 B 组清单。

## 从验证到 GRPO

首轮验证用相同的 20 个 validation ID。对照 `rescore_v1_3/rescore_summary_v1_3.json`，Base 和 SFT 的 outcome 通过数分别为 11 和 14，未知 8 和 5，strict 通过数为 6 和 7，未知均为 3，严重违规 9 和 7。SFT 的 `CARL-RET-0035` 因上下文预算中断，仍在 20 次尝试内。这是对预实验轨迹的复评，与最终测试分开解释。

`prepare_carl_grpo_v1.py` 排除 pilot 任务 0200、0259 及其来源组，按类别排序后用 `Random(42)` 打乱各池。先按来源容量从小到大为每类尝试选择一个 SFT 未见任务，再补齐至每类 4 个，来源组全局不重复。正式 24 个任务中，20 个任务 ID、22 个来源组已见于 SFT。4 个未见 ID 中只有 2 个同时来自未见组，不能当成独立测试。契约中的 `task_approved` 仍为 false，历史 GRPO 使用专门的轮内准入逻辑，见 `run_carl_grpo_v1.py`。

## 离线重查

在完整本地归档根目录执行。默认仅需 Python 3.11+ 标准库及仓库脚本。可选的 `--tokens` 在 Python 3.12.10、Jinja2 3.1.6、tokenizers 0.23.3 下实测通过，使用本地渲染器复核冻结模板，不还原云端 Transformers 训练进程。

```bash
python -B scripts/verify_carl_data_v1.py
python -B scripts/verify_carl_data_v1.py --tokens
```

需要 `_upstream/tau2-bench-verified/`、`docs/dataset/`、`docs/evaluation/`、`docs/experiments/` 的冻结输入及 `results/` 下的 sft、rollouts、evaluation、first_rental 和 final_evaluation 原始归档。公开汇总表无法替代这些输入。脚本只读，缺文件或校验不一致时退出。无需模型权重主体、GPU、在线接口或反序列化 optimizer。

