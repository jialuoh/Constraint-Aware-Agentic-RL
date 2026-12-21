# SFT validation and GRPO training behavior

补充第一次租卡的 Base/SFT 验证及正式 GRPO 期间的 Rollout 诊断。以下数据来自已有冻结记录，未追加采样、参数更新或修改评估器。独立测试见 [final_results_v1.md](final_results_v1.md)。

## 1. SFT 验证

83 条示范用于 SFT 训练，表内为另外 20 个固定 validation 任务的单次交互结果（第一次租卡，后续使用冻结 v1.3 规则离线复核）。

| Metric | A Base | B SFT |
| :--- | ---: | ---: |
| Outcome success | 11/20 (55%) | 14/20 (70%) |
| Strict success | 6/20 (30%) | 7/20 (35%) |
| Confirmed critical violation | 9/20 (45%) | 7/20 (35%) |
| Complete trajectories | 20/20 | 19/20 |
| Mean V4, scorable only | −0.1354 (16) | 0.1091 (16) |

![Base and SFT validation](../figures/carl_v1/sft_validation.png)

Outcome 未决数为 8/5，Strict 未决数为 3/3。成功率以 20 个计划任务为分母，奖励均值以各自 16 条可评分轨迹为分母；可评分子集不完全相同。13 个双方均可评分的配对任务上，SFT−Base 的平均奖励差为 +0.1599。该阶段只用于训练链路的初步判断，不能将描述性改善等同于显著的泛化增益。最终自建测试中 A/B Outcome 均为 75%、Strict 均为 45%，官方子集成功率为 42.5%/47.5%。

## 2. 正式 GRPO 的在线训练 Rollout

五个 run 使用共同的冻结 SFT 初始化和相同的 24 个训练任务名单及顺序，每个任务采样 4 条轨迹，每轮两个任务组。每条采样同时记录二值结果 reward_c 和完整 V4 reward_d；C/D/E 仅用对应奖励计算实际更新的 advantage。故可以用统一 V4 评价不同奖励策略产生的训练轨迹，而不直接比较不同定义的训练 reward。

| Run | Admitted / 96 | Outcome (admitted) | Mean V4 (admitted) | Critical / 96 | Informative groups | Optimizer steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 93 | 67.74% | 0.3670 | 26 | 9 | 14 |
| D1 | 92 | 67.39% | 0.5364 | 16 | 16 | 22 |
| C2 | 90 | 70.00% | 0.3005 | 29 | 13 | 16 |
| D2 | 93 | 66.67% | 0.3768 | 25 | 17 | 22 |
| E1 | 91 | 71.43% | 0.4550 | 22 | 14 | 22 |

![Training reward and critical violations](../figures/carl_v1/grpo_training_behavior.png)

D 相比 C 在两个 seed 下的训练轨迹平均 V4 都更高、确证严重违规都更少。这里 V4 和二值结果只统计单轨迹准入样本，严重违规统计全部 96 次尝试。单轨迹准入不等于整个四轨迹组准入或实际进入参数更新。各方法的有效更新步数也不相同。

进一步按前六轮与后六轮（各 48 次计划采样）汇总：

| Run | Outcome first → last | V4 first → last | Critical first → last (count / 48 each) |
| :--- | ---: | ---: | ---: |
| C1 | 62.22% → 72.92% | 0.337 → 0.395 | 12 → 14 |
| D1 | 65.91% → 68.75% | 0.585 → 0.492 | 6 → 10 |
| C2 | 67.44% → 72.34% | 0.100 → 0.484 | 19 → 10 |
| D2 | 64.44% → 68.75% | 0.344 → 0.407 | 12 → 13 |
| E1 | 67.44% → 75.00% | 0.408 → 0.498 | 11 → 11 |

前后六轮的任务不是同一批；每轮采样在该轮参数更新前完成。图中每个时间点同时受任务难度、采样及当前策略影响，因此不是固定验证集学习曲线。后半段的结果奖励均值较高，但不能将其归因为训练造成的性能增长；D1 后半段 V4 反而降低。不存在依据这批记录证明所有 run 持续改善的结论。

## 3. 与最终测试的关系

最终测试固定在训练结束后的七个模型，采用不同任务集合、greedy 解码与预先冻结的评估协议。对 C/D 两个 seed 平均，自建测试 Strict 为 47.5%/50%，确证严重违规率为 22.5%/25%，官方成功率为 42.5%/38.75%。训练阶段 D 相对 C 的 V4 与违规优势没有在独立测试上表现为稳定的综合优势。

解释这一差异时，需要区分已观察到的事实和可能原因：

- 训练证据来自不断更新的策略与不同训练任务，最终测试则来自固定最终策略和独立任务。训练中使用 temperature=1 的采样，测试使用 greedy；不能直接比较两者绝对成功率。
- D 优化的是含部分进度、工具有效性及硬门控的轨迹奖励，不是严格业务成功率本身。已有高奖励但 Strict 不通过的案例，以及评分层冗余调用压力测试，说明存在代理目标错位的可能，但不能证明策略主动投机。
- 仅读取 24 个正式训练任务、每 run 96 次尝试、14–22 次实际 optimizer step；任务覆盖、探索及更新预算可能限制泛化。两 seed 与小测试集也不足以建立稳定收益。
- GRPO 未做周期性固定验证集评估、早停或最佳 checkpoint 选择，正式结果使用预先确定的最后轮次 adapter。不能据此断定过拟合、最后轮次退化或中间 checkpoint 更优。

冻结评估器的工具覆盖局限见 [评估器审计](evaluator_audit_v1.md)。现有测试不作重评。结论以原始测试及冻结统计为准，不用测试结果调整模型或重新筛选 checkpoint。

## Reproduction

图表使用 [sft_validation_metrics.csv](../../results/public_summary/v1/sft_validation_metrics.csv)、[grpo_training_round_behavior.csv](../../results/public_summary/v1/grpo_training_round_behavior.csv) 及原 [training_metrics.csv](../../results/public_summary/v1/training_metrics.csv)。

```bash
python scripts/plot_carl_training_behavior_v1.py
```

本地持有冻结的 rescore 与正式训练记录时可用 `--recompute` 从原始汇总与逐轮 manifest 重新提取两张 CSV。脚本校验每轮 manifest 哈希、逐轮完成记录、固定任务顺序，并核对已公开的整体训练汇总；不要求权重或外部 API。

```bash
python scripts/plot_carl_training_behavior_v1.py --recompute
```

SFT 数据源：`results/first_rental/v1/rescore_v1_3/rescore_summary_v1_3.json`。GRPO 数据源：`results/grpo/v1/<formal_run>/round_*/round_manifest.json`、`round_complete.json` 和 `run_summary.json`。仅公开聚合数据，不公开原始 rollout、模型或用户信息。

## Related work

[AgentGym-RL](https://arxiv.org/abs/2509.08755) 与 [ToolRL](https://arxiv.org/abs/2504.13958) 都分别展示基准评估和训练行为诊断；本报告沿用这种分层呈现方式，不直接比较不同基准或实验规模的绝对成绩。
