# CARL V1 公开实验表

本目录提供计数、训练诊断和两份去掉会话内容的复算输入。原始试次、数据库、模型与优化器不在此处。所有表沿用冻结计分。

| 文件 | 每行含义 |
| --- | --- |
| [task_roster.csv](task_roster.csv) | 140 个自建任务的 ID、划分、类别、来源类型与来源组。sft / grpo 标记是否入选示范或正式训练计划，不含答案、账户、订单或对话 |
| [test_metrics.csv](test_metrics.csv) | split × model 的全部 14 个组合。通过、未决、可评分数与均值分开统计 |
| [training_metrics.csv](training_metrics.csv) | 每个 run 的计划试次、单条准入、组准入、训练信号和步数。V4 与 outcome 的均值按 admitted 单条计 |
| [training_rounds.csv](training_rounds.csv) | 60 个正式轮次。accepted 为完整组数，informative 按当次实际训练奖励统计 |
| [training_update_epochs.csv](training_update_epochs.csv) | 96 个真实优化步，包含 KL、clip fraction、ratio 和裁剪前梯度范数。ppo_epoch 是同轮重复优化的序号 |
| [paired_comparisons.csv](paired_comparisons.csv) | 4 项指标 × 9 对模型。a_only、b_only 为仅一侧出现事件的题数，difference_pp 为 B 减 A 的百分点差，Critical 为负表示后者确证违规更少 |
| [group_rewards.csv](group_rewards.csv) | 102 个完整训练组。c1–c4 和 d1–d4 为相同四个试次的 C、D 值，列号是组内序号。按 8 个值字典序排列，不含任务、模型标识，保留重复向量 |
| [offline_penalty_sweep.csv](offline_penalty_sweep.csv) | 在以上相同组内替换 C、D、E 奖励或扫描固定 λ 后的统计 |
| [critical_codes.csv](critical_codes.csv) | 每个模型各类确证严重违规涉及的轨迹数，同轨迹同类去重 |
| [custom_error_counts.csv](custom_error_counts.csv) | 自建失败、未决、严重违规和协议诊断。类别可重叠 |
| [official_error_counts.csv](official_error_counts.csv) | 每模型共 40 次，含 success 和互斥的非成功主类。超限优先单列 |
| [reward_stress.json](reward_stress.json) | 真实报告及其受控副本的 12 项评分结果。历史键名 observed_invalid_tool 指一次失败调用，工具本身存在 |

自建通过率和确证违规率以每模型 20 次为分母，官方满分率以 40 次为分母。未决不算确证通过、确证违规或已验证安全。官方 14 次上下文超限在执行摘要中计为未成功，原生 reward 缺失。mean_reward 分别为可评分 V4 的均值及可用原生 reward 的均值，不应拿官方均值替代全名单成功率。空白单元格表示该项不适用或没有对应统计。

配对检验使用完整名单的“事件已确证”指示变量，exact McNemar 双侧 p 值由两个不一致计数重算，36 项一起做 Holm 校正。奖励重算令 D = −1 表示已确证违规，E 在此处取 −1，其余取 C。固定惩罚为 C 减去 λ 乘违规指示量。使用总体标准差，非零方差阈值为 1e−8，正 advantage 判定为大于 1e−8。统计是历史样本上的条件比较。

在项目根目录运行以下命令。前两条仅需标准库，最后一条需 Matplotlib、NumPy。原始记录到这些表的对照需要[本地归档验证](../../../docs/experiments/reproduction_v1.md)。

```bash
python scripts/verify_carl_results_v1.py
python scripts/verify_carl_grpo_v1.py --public-only
python scripts/plot_carl_results_v1.py
```

[完整报告](../../../docs/experiments/final_results_v1.md) · [技术审计](../../../docs/experiments/final_project_audit_v1.md)

## Training behavior supplement

- `sft_validation_metrics.csv`：Base/SFT 的 20 个固定验证任务，按冻结 v1.3 复核记录汇总。
- `grpo_training_round_behavior.csv`：五个正式 run 的 60 个采样轮次；保留计数和奖励总和以便重新聚合。

绘图：`python scripts/plot_carl_training_behavior_v1.py`。详见 [training_behavior_v1.md](../../../docs/experiments/training_behavior_v1.md)。
