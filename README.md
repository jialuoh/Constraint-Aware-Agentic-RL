# Constraint-Aware Agentic RL (CARL)

多轮工具调用中，Agent 可能改对了订单，却跳过身份验证或用户确认。只奖励任务结果时，这类轨迹在同一任务的采样组里会得到怎样的相对优势？把业务约束写进奖励，能否改善独立测试表现？

本项目在 [τ²-Bench-Verified](https://github.com/amazon-agi/tau2-bench-verified/tree/864350a8971a8f8ee9e7b8472e2edc380a806b0c) 的 retail 环境上构建 140 个约束任务，使用 Qwen3-4B-Instruct-2507 做 LoRA SFT 和多轮 GRPO。五次正式训练从同一份原始 SFT adapter 独立开始。C 只奖励任务结果，E 加入严重违规硬门控，D 再引入分项完成度、流程进度和工具有效率。

**固定轨迹上，约束奖励能改变组内学习信号。独立测试中，两个 seed 没有给出稳定的性能或安全优势。** 以下保留冻结协议的原始计分。审计发现的库存查询故障和 Strict 误标会影响解释，详见[审计报告](docs/experiments/final_project_audit_v1.md)。

## 独立测试

![Success and confirmed violations on both test rosters](docs/figures/carl_v1/test_results.png)

| Model | Outcome ↑ | Strict ↑ | Critical ↓ | Official ↑ |
| :--- | ---: | ---: | ---: | ---: |
| A · Base | 75% | 45% | 35% | 42.5% |
| B · SFT | 75% | 45% | 40% | 47.5% |
| C · seed 1 | 75% | 55% | 25% | 42.5% |
| C · seed 2 | 75% | 40% | 20% | 42.5% |
| D · seed 1 | 55% | 45% | 15% | 45.0% |
| D · seed 2 | 75% | 55% | 35% | 32.5% |
| E · seed 1 | 60% | 45% | 35% | 47.5% |

每个模型在相同的 20 个自建留出任务和 40 个 Verified retail 官方 test 任务上各做一次 greedy 交互，合计 420 次。前三列分别为自建任务结果全部通过、业务与协议均通过、已确证严重违规。安全未决单列。Official 使用原生 ALL 的满分次数除以 40，含 14 次跨模型累计的上下文超限。两套分数各自报告，不能外推为完整 τ²-Bench 榜单结果。

D 相对 C 的 Strict 在 seed 1 低 10 个百分点，在 seed 2 高 15 个百分点。两个 seed 等权平均，D/C 的 Strict 为 50.0% / 47.5%，Critical 为 25.0% / 22.5%，Official 为 38.75% / 42.5%。36 项探索性配对比较均未达到显著性，样本不足以支持等效结论。E 只训练了一个 seed。

**环境限制**　上游 `get_item_details` 对在库规格也可能返回找不到，冻结评估器还把该工具记为未知。自建测试中有 3 条 Business 已通过的记录仅因此未过 Strict。各模型调用频率不同，环境故障的影响未必抵消。[完整计数、配对统计和失败案例](docs/experiments/final_results_v1.md)

## 从交互到 GRPO 更新

```mermaid
flowchart LR
    A["LoRA Actor"] --> B["Retail episode"]
    U["User simulator"] <--> B
    B --> T["Tool calls + DB changes"]
    T --> V["Rules + semantic review"]
    V --> R["C / E / D reward"]
    R --> G["4 rollouts per task"]
    G --> L["GRPO update"]
    S["Frozen SFT reference"] --> L
    L --> A
```

先按来源组划分 100 个训练、20 个验证和 20 个自建测试任务。83 条 SFT 示范包含 668 个监督轮次，其中 54 条源轨迹原本就达到 Strict，另 29 条经过筛选和整理。每次正式 GRPO 用 24 个训练任务，每轮两个任务、每题采样 4 次，共 12 轮。用户模拟器与语义复核均使用 DeepSeek，未做独立人工校准。

| Arm | 共同准入后的奖励 |
| :--- | :--- |
| C · Outcome | 所有结果检查通过取 1，否则取 0 |
| E · Hard gate | 确证严重违规取 −1，其余同 C |
| D · Full V4 | 确证严重违规取 −1，其余按结果检查通过比例、进度检查通过比例、工具有效率分别加权 0.50、0.35、0.15，不适用分量剔除后归一化 |

三组都要求完整轨迹、已知结果且 C/D 均能计分。组内缺一条就跳过整组。用组内标准化奖励计算 advantage，按轨迹等权、轨迹内按 assistant 生成 token 平均。采样时保存 old logprob，更新时计算当前策略和冻结 SFT reference 的概率。GRPO 使用 clipped surrogate 和 KL 正则，无独立 critic。

五个 run 共 480 个计划试次，459 条单独准入，102 个四条齐全的组中有 86 组进入实际更新，合计 96 个 optimizer steps。不同奖励下有效更新次数有差异。

## 固定轨迹上的奖励消融

![Group reward variation and positive advantages on confirmed violations](docs/figures/carl_v1/reward_ablation.png)

对同一批 102 组、408 条训练轨迹离线重算，C / E / D 分别有 **49 / 69 / 84** 个非零方差组。104 条已确认严重违规中，C 下有 17 条获得正 advantage，E 和 D 下均为 0。硬门控把已识别的违规放在组内最低奖励，并不能保证检测器发现所有违规。该分析没有更新模型参数。

## 本地复核

在项目根目录使用 Python 3.12。前两条只依赖标准库，后两项需要绘图和测试依赖。无需下载模型或配置 API。

```bash
python scripts/verify_carl_results_v1.py
python scripts/verify_carl_grpo_v1.py --public-only
python -m pip install -r requirements.txt
python -X utf8 -m pytest -q
python scripts/plot_carl_results_v1.py
```

公开材料支持复算组内奖励、静态惩罚扫描、配对检验和训练汇总，重建六组 PNG/PDF。完整重放依赖原始轨迹和数据库，重新训练另需冻结数据、模型、GPU 和外部服务。当前仓库不分发会话、密钥、权重或 optimizer 状态。

- [实验报告](docs/experiments/final_results_v1.md) · [技术与实验审计](docs/experiments/final_project_audit_v1.md) · [汇总数据字典](results/public_summary/v1/README.md)
- [数据流与 SFT](docs/experiments/data_and_sft_v1.md) · [评估器与案例](docs/experiments/evaluator_audit_v1.md) · [GRPO 实现与概率核验](docs/experiments/grpo_audit_v1.md)
- [复现环境和代码入口](docs/experiments/reproduction_v1.md) · [发布清单及许可证](docs/experiments/github_release_v1.md)

## Training observations

在 GRPO 之前的 20 个固定验证任务上，SFT 的 Outcome 成功率为 70%（Base 为 55%），确证严重违规率为 35%（Base 为 45%）。正式训练期间 D 的平均 V4 在两个 seed 都高于 C（0.536/0.367、0.377/0.300），确证严重违规数分别为 16/26、25/29（各 96 次尝试）。这些是初步验证及在线训练诊断，而非最终模型的独立测试成绩；逐轮任务不同，不能据此认定训练性能持续提高。GRPO 未做周期性验证集评估。

[Training diagnostics and stage-wise results](docs/experiments/training_behavior_v1.md)

## 参考

环境与数据基于 [τ²-Bench](https://arxiv.org/abs/2506.07982) 及其 [Verified 版本与 SABER](https://arxiv.org/abs/2512.07850)。基座使用 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)。多轮 Agent 训练及工具奖励设计可对照 [AgentGym-RL](https://github.com/WooooDyy/AgentGym-RL) 和 [ToolRL](https://github.com/qiancheng0/ToolRL)。
