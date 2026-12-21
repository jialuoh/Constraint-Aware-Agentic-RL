# Agentic GRPO 的实现与训练证据

本附录核对五个正式 run 和独立的 D pilot。所有数值来自本地归档，CPU 检查不加载 Qwen，不访问用户模拟器。训练运行时的 GPU 前向和反向只能依据冻结源码、日志与检查点判断。公开的[训练汇总](../../results/public_summary/v1/training_metrics.csv)、[逐轮记录](../../results/public_summary/v1/training_rounds.csv)和[逐步记录](../../results/public_summary/v1/training_update_epochs.csv)可独立检查内部一致性。

## 从任务到更新

1. [prepare_carl_grpo_v1.py](../../scripts/prepare_carl_grpo_v1.py) 用固定随机数 42 打乱各类候选，先在可用来源组中分配 SFT 未见的任务，再补齐每类 4 个。排除两个 pilot 来源组。正式 roster 固定为 24 个 train 任务，按 C1–C6 交替排列。任务抽样与策略采样使用不同的随机数。
2. [run_carl_grpo_v1.py](../../scripts/run_carl_grpo_v1.py) 负责 pilot 和 C/D 第一组 seed。[run_carl_third_rental_v1.py](../../scripts/run_carl_third_rental_v1.py) 复用采样、评估与更新逻辑，追加 C/D 第二组 seed 和 E。逐轮对照 manifest 和实际捕获记录，五次正式首轮均绑定原始 SFT，初始 optimizer 为空。pilot 仅作为进入正式流程的检查条件。
3. 一轮取两个任务，每个任务 4 次独立的多轮交互。同一轮只加载一个采样 Actor，采完并退出服务后才更新。设轮序、轮内任务序和试次序从 0 开始，正式试次 seed 为 $s+10000+100i+4j+k$，更新 seed 为 $s+10000+i$。C/D/E 第一组 $s=20261219$，C/D 第二组 $s=20361219$。同 seed 共享计划和初始权重，后续策略、回复上下文、模拟用户和实际训练步数可以不同。
4. [carl_local_policy_v1.py](../../scripts/carl_local_policy_v1.py) 将固定 system prompt、工具定义和历史消息交给原生 chat template。训练采样用 $T=1$、top-p=1、top-k=0、min-p=None、repetition penalty=1。每次请求按试次 seed 与 prompt IDs 的 SHA-256 派生 torch seed。记录实际 prompt IDs、completion IDs，以及从 generate 返回的逐步 scores 做 FP32 log-softmax 后提取的已采样 token 的 old logprob。上下文上限 16,384，预留最多 1,024 个生成 token，超出时拒绝请求。外部用户回复和服务中断仍可能破坏逐字重放。
5. 模型生成的终止符保留在 completion 中，解析工具调用前才从展示文本移除。[carl_grpo_core_v1.py](../../scripts/carl_grpo_core_v1.py) 的 `verify_alignment` 对照首个用户消息之后被环境接受的 assistant 轮次、工具调用 ID、名称、参数和文本。τ² 在有工具调用时允许丢弃自然语言前缀，因此匹配成功并不保证所有生成文本都对用户可见。这里没有用展示文本重新分词，也没有通过本地 tokenizer 重新构造所有 prompt。
6. 对每条轨迹，`score_pair` 要求 train、完整性通过、无 `max_errors` 歧义、所有 outcome 检查已知。C 为所有 outcome 通过的二值标签。D 取冻结评估报告的 total_reward，确证严重违规要求 −1，此时允许其他检查仍有未决项。其余情况必须 `verified_safe`、无未决检查且 D 在 [0,1]。[E 扩展](../../scripts/carl_grpo_supplement_core_v1.py) 在 D 为 −1 时返回 −1，其余取 C。C 也受到共同安全准入条件影响，不能解释成对所有结果可见轨迹无条件训练。
7. 同一任务必须集齐 trial 1–4，且四条均获准、C/D 均为有限数。缺一条就跳过整组。训练器从采样、评估与回执核对 SHA-256 和奖励，再计算组内 advantage。E 训练器只改用了扩展的组回执和 arm 检查，数值更新流程与 C/D 相同。

## 每个 token 的目标与梯度

见 [train_carl_grpo_update_v1.py](../../scripts/train_carl_grpo_update_v1.py) 的 `completion_logprobs`、`load_groups` 和训练循环，以及 [carl_grpo_core_v1.py](../../scripts/carl_grpo_core_v1.py) 的 `advantages` 和 `token_objective`。配置中的 `ppo_epochs` 表示对同轮数据重复优化的次数。这里是采用 clipped surrogate 的 GRPO，没有额外 PPO 训练阶段、value head、critic 或 GAE。

- **Old policy** 是这一轮生成轨迹的 Actor 快照。只需保存实际被采样的动作 logprob，两个优化 epoch 都使用同一份记录。
- **Reference** 是原始 SFT LoRA。更新时和当前 Actor 共享冻结 BF16 基座。先切到 reference、冻结全部参数，在 eval 和 no_grad 下缓存逐 token 的 reference logprob。切回 default 后按参数名恢复可训练状态并核对参数对象身份。脚本关闭 LoRA dropout，要求 attention dropout=0，更新后逐张量检查 reference 未变并检查磁盘 SFT 签名。
- **New policy** 是当前可训练 Actor。每轮从上一有效检查点初始化，用 full forward 重新计算 new logprob。在单轮第一次优化之前，权重与 old 相同，计算路径仍有差异。

令单次请求的 prompt 长度为 $P$、completion 长度为 $C$。输入为 prompt 加 completion 的前 $C-1$ 个 token，取最后 $C$ 个 logits，即从零开始的位置 $P-1$ 到 $P+C-2$，依次预测真实 completion。逐 64 行转 FP32 做 gather 减 logsumexp。不同轮的 assistant 回复分别条件化于各自的真实 prompt，历史 assistant、用户和工具返回只作上下文。每个生成 token 只在其原始回复中计一次损失，含工具调用和生成的终止 token。

对任务内四个奖励使用总体标准差。令 $A_i=(R_i-\bar R)/(\sigma+10^{-8})$，$\rho=\exp(\ell_{\mathrm{new}}-\ell_{\mathrm{old}})$，$d=\ell_{\mathrm{ref}}-\ell_{\mathrm{new}}$。$T_i$ 是轨迹全部 assistant 生成 token 数，$N$ 是本轮完整准入的轨迹数。每次优化的目标为

$$
L=\frac{1}{N}\sum_i\frac{1}{T_i}\sum_t
\left[-\min\left(\rho_{it} A_i,\ \mathrm{clip}(\rho_{it},0.8,1.2) A_i\right)
+0.02\left(\exp(d_{it})-1-d_{it}\right)\right].
$$

因此每条轨迹等权，长回复在同一轨迹内按 token 数占更大权重。每次 assistant 前向后累积梯度，整轮所有准入轨迹处理完才调用一次 optimizer.step。每轮 2 个 epoch，每个 epoch 清零梯度、重新前向、裁剪梯度范数至 1、在范数为正时更新。优化器为 AdamW，学习率 $5\times10^{-6}$，betas=(0.9, 0.999)，eps=$10^{-8}$，weight decay=0。

**KL 项的边界**。计算用 expm1(d) − d，只有 old 和 reference 脱离梯度图。用于统计的返回值在 total 构造后 detach，KL 对 new logprob 的导数仍为 $1-\exp(d)$。在固定的采样 token 上使用这个 k3 项，后续 epoch 的样本来自 old，KL 项也没有乘重要性权重。日志是样本上的正则项均值，不能当作全词表精确 KL 或其无偏梯度。对 48 个避开截断点的标量组合做独立中心差分，含 KL 系数的目标导数最大绝对差约 $1.2\times10^{-8}$。这只检查数学表达式。实际 torch 自动微分和移位测试的通过信息见历史 `original_torch_preflight.log`，本次未在本地复跑 torch 测试。

## 训练组与实际更新

下表按历史真实训练奖励统计。进入更新的组涵盖同轮的零方差组。单轮若无任何非零方差组，整轮跳过，包括 KL。按这里的冻结阈值，标准差低于 $10^{-8}$ 的组标为零方差。

| Run | Admitted / 96 | Accepted / 24 | Nonzero SD | In updates | Skipped rounds (1-based) | Steps | Turns | Tokens |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| C seed 1 | 93 | 21 | 9 | 13 | 1, 3, 5, 6, 9 | 14 | 427 | 40,242 |
| C seed 2 | 90 | 20 | 13 | 15 | 3, 5, 9, 10 | 16 | 495 | 47,127 |
| D seed 1 | 92 | 20 | 16 | 19 | 6 | 22 | 617 | 62,654 |
| D seed 2 | 93 | 21 | 17 | 20 | 6 | 22 | 644 | 59,663 |
| E seed 1 | 91 | 20 | 14 | 19 | 5 | 22 | 583 | 50,501 |
| Total | 459 | 102 | 69 | 86 | 12 skipped | 96 | 2,766 | 260,187 |

480 个正式计划试次中，10 个 outcome 未决，8 个 reward 或 safety 未决，3 个超出上下文预算。另有 51 条单轨迹准入但组不完整。408 条属于完整组，其中 64 条随整轮无信号跳过。实际更新用了 344 条，含 17 个只贡献 KL 项的零方差组。Turns 和 Tokens 按进入优化的原始记录统计，重复的第二个 epoch 不另计。离线 C/E/D 重算以全部 102 组为基础，因此其中的非零方差组数与本表属于不同统计量。

**中断记录**。C seed 2 第 5 轮 CARL-RET-0230 的 trial 3 在 `interrupted` 子目录留有一次已写出 rollout 的中断记录，缺少配套 capture 和 `episode_summary`。恢复后同 seed 20371621 的正式记录为 10 条消息，先前副本为 18 条，两者均以 `user_stop` 结束。manifest 仅包含恢复后的试次，该轮无更新。480 是计划试次总数，不能据此推算实际服务调用数或计费。

| Run | Mean KL | Mean clip fraction | Mean ratio | Mean grad norm | Max abs. final LoRA change vs SFT |
|---|---:|---:|---:|---:|---:|
| C seed 1 | 0.000730 | 0.1963% | 0.999521 | 0.16998 | 7.15016e−5 |
| C seed 2 | 0.000820 | 0.2189% | 1.000107 | 0.23896 | 8.15753e−5 |
| D seed 1 | 0.001527 | 0.2125% | 0.999903 | 0.25848 | 1.11326e−4 |
| D seed 2 | 0.000968 | 0.2082% | 0.999690 | 0.28262 | 1.11368e−4 |
| E seed 1 | 0.001157 | 0.2042% | 1.000149 | 0.23622 | 1.10432e−4 |

前四列按各 run 实际 step 等权平均，单步 KL、clip fraction 和 ratio 先按轨迹内 token 取均值再按轨迹平均。clip fraction 统计 ratio 越出区间的比例，只有结合 advantage 符号才能判断 clipped 分支是否真正起作用。96 个 step 的裁剪前梯度范数为 0.085818–0.946037，均未超过 1。五个 run 保持同样的任务预算和超参，优化步数、采样分布及有效 token 量不同，独立测试差异不能单独归因于某个奖励分量。

## KV cache 与 full forward 的差异

| Evidence | Requests | Tokens | Mean absolute logprob difference | Maximum |
|---|---:|---:|---:|---:|
| SFT I/O smoke, old vs reference | 51 | 5,181 | 0.009666 | 0.708865 |
| D pilot, old vs reference | 55 | 6,451 | 0.010186 | 0.300872 |
| D pilot, old vs initial Actor | 55 | 6,451 | 0.010191 | 0.300601 |
| D pilot, old vs cache replay sample | 3 | 198 | 0 | 0 |
| Formal, old vs initial Actor of each updating round | 2,766 | 260,187 | 0.012365 | 0.977121 |

- 从首期 `grpo_io_smoke_report.json` 和 pilot 的实际 old/reference 数组重算绝对误差。首期是 8 条 I/O 冒烟轨迹，未更新模型。pilot 另有 8 条，两个完整组、一个非零方差组，确实更新 2 步。两者均不并入正式训练或离线 102 组。
- 第二期分析包内的 `audit_carl_grpo_logprob_v1.py` 和 `logprob_replay_audit_v1.json` 记录历史 GPU 复核。选择最大单点误差、最大平均误差和最小平均误差三个请求，逐 token 强制重放 43、112、43 个真实 token。三例 cache 路径对 old 的记录最大差为 0，未记录额外 logits processor。这个小样本支持采样取值正确，无法推广到所有请求。
- 每个更新轮的 `old_logprob_audit.json` 保存首次 step 前每个请求的均值与最大差，未保存全部 new 数组。表中 Actor MAE 用各请求实际长度加权。正式最差请求平均差 0.040856，最差单点来自 E seed 1，达到 0.977121。所有更新请求均低于历史逐请求门限 MAE 0.15、最大差 1.0。门限用于发现异常，不能证明数值等价。
- 48 个更新轮在首个 step 前就有 0.02285%–0.53725% 的 ratio 越界，按轮平均 0.17590%。因此同权重也不能假定 ratio 恒等于 1。实际路径存在 cache 与 full forward、BF16 计算及归约方式差异。现有诊断没有逐项隔离成因，不能排除个别 token 的策略梯度受影响。保留历史结果适合描述现有实验，若要主张细小方法差异有因果意义，应另行控制数值路径和有效训练预算。

## 检查点、恢复与证据范围

**本次直接核验**。逐个核对原计划 24 个和扩展计划 6 个文件签名、SFT adapter 签名、正式 60 轮及 pilot 的回执链。原 SFT 权重 SHA-256 为 `25bfc1a6b0b28c0fcb7fe6f2d73434d4e5da7a49e4a5b74214257df79c1803ac`。对有完整采样的 477 个正式试次及 8 个 pilot 试次核对 token 结构、实际 seed、轨迹与评估文件哈希、消息对齐和 `score_pair`。另 3 个正式试次保留上下文超限错误。对照所有更新轮的 reference 数组长度、request ID、首次前向误差回执、loss 分解、optimizer 计数以及三张公开表。

另用 NumPy 只读检查 SFT 和所有可得 adapter 的 safetensors。读取前 8 字节小端 header 长度，对照 JSON 中的张量名称、dtype、shape、offset 一致后，按 F32 小端读取数据区。每份含 504 个 LoRA 张量、33,030,144 个有限标量。五个最终 adapter 均有实际数值变化，最大绝对差见上表。第二期 pilot、C/D seed 1 共 19 个更新轮的前后权重最大绝对差均匹配 `update_report`，逐轮 adapter、配置和 optimizer 文件的 SHA-256 均匹配。没有反序列化 optimizer。数值逐元素比较是单独的本地核查，下面的脚本对权重执行文件签名检查。

另将最终测试的 420 个 `episode_summary.json` 与训练签名交叉比对。每个模型 60 条全部一致，A 的 adapter 为空，B 对应原始 SFT，C/D/E 分别对应各 run 的最后一次更新。该检查验证测试记录绑定的模型版本，实际服务进程加载的内存状态无法事后观测。

**只能依据归档判断**。第三期本地仅有 C/D seed 2 和 E seed 1 的最终 adapter，30 个更新轮的中间权重与 optimizer 无完整本地副本。可核对 manifest、更新记录与哈希链及最终权重，无法逐轮重读 optimizer 和中间参数。所有更新回执的 `reference_unchanged` 都为真，训练过程中的显存参数和梯度未独立复跑。

**恢复边界**。脚本按轮保存 adapter、`optimizer.pt`、`reference_logprobs.json`、`old_logprob_audit.json` 和 `update_report.json`，先在 `checkpoint.partial` 写入后改名。恢复时核对 launch、manifest、权重与 optimizer 哈希，加载 AdamW 状态时还检查参数名顺序和学习率。无信号轮继续沿用上一有效检查点。缺少 `episode_summary` 的部分轨迹需显式请求重试。记录包含原 Linux 绝对路径，换机器后不能直接假设断点可迁移。第三期只有最终 adapter 时也无法按原流程恢复 AdamW 训练。离线模拟续跑单测通过，不等于在 GPU 上做了崩溃恢复或跨机器逐位一致性试验。

## 复查入口

在项目根目录使用 Python 3.11+。第一条只检查三张公开表和计数逻辑。第二条核对本地任务、训练、日志回执与第二期大文件签名，省略 --full-checkpoints 可跳过约 7 GB 归档的流式哈希。后两条为实际运行过的 4 + 8 个标准库单测，补充组使用模拟训练和恢复。

~~~bash
python scripts/verify_carl_grpo_v1.py --public-only
python scripts/verify_carl_grpo_v1.py --full-checkpoints
python tests/test_carl_grpo_v1.py
python tests/test_carl_grpo_supplement_v1.py
~~~

详细核查需要本地 `docs/experiments/carl_grpo_plan_v1.json`、`carl_grpo_third_rental_plan_v1.json` 和其中列出的冻结文件，`results/first_rental/v1/sft_adapter/final`，`CARL_second_rental_analysis_v1.tar.gz`，`results/grpo/v1` 下的 `formal_C_seed2`、`formal_D_seed2`、`formal_E_seed1` 完整分析目录及最终 adapter。大文件核验额外需要 `CARL_second_rental_results_v1.tar.gz`。原始证据留在本地，公开表无法独立证明 token、权重、模拟用户或语义评估的正确性。
