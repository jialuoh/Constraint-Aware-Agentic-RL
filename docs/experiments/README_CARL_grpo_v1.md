# CARL Agentic GRPO V1（第二次租卡）

## 实验目的与设计

首次租卡进行了 SFT、Base/SFT 验证和 GRPO I/O 冒烟，尚未执行真实 RL 参数更新。评估器 V1.3 离线复评已使训练试验的 8 条轨迹均可评分。正式研究比较：

- C：从相同 SFT adapter 初始化，仅使用 `float(outcome_success)`（业务结果判定，不加进度/协议/安全惩罚）。
- D：从相同 SFT adapter 初始化，使用原 CARL V4 奖励（outcome 0.50，progress 0.35，validity 0.15；确证严重违规 -1）。
- 参考策略是冻结的 SFT adapter，而非原始裸 Base。Actor 仍使用原 rank=16 LoRA。
- 两组计划任务、源组筛选、种子、工具 schema、用户模拟器、judge、上下文预算、G=4、每次计划 2 任务、学习率 5e-6、clip 0.2、KL 系数 0.02、每采样轮最多 2 次参数更新、AdamW（无 weight decay）相同。
- 正式计划默认从 train 100 条里预先分层选 24 条（每类 4 个，不重复来源组，尽可能兼顾 SFT 未见任务；不选两个 pilot 任务），共 96 次尝试/组。只是初始规模建议，先根据 pilot 的实测时间和显存决定是否扩展。不能把该子集宣称为使用全部 100 条训练。正式计划一旦开始不修改。
- Pilot 从原 SFT 出发，只训练 D；使用两条原 I/O 任务各新采 4 条，旧 8 条只用于 I/O 检查。Pilot 权重不作为 C/D 正式起点，不作为最终效果。
- 只读 train。validation 和两个测试集不参与 rollout 训练；没有修改冻结测试标签。正式最终评估脚本和外部官方测试需另做，不能用训练奖励替代泛化指标。

## 数据流

每采样轮启动一个本地策略服务（Actor 固定），用 Tau2 环境和固定 DeepSeek 用户模拟器交互；每次代理生成均保存 prompt_ids、completion_ids、逐 token old_logprobs、工具调用及实际可见文本。与环境接收的助手消息进行逐轮严格核对；初始问候、用户消息、工具响应仅为状态，不作为动作 loss。解析错误但确实被环境接收的动作不据此过滤。上下文超限、链路异常、证据不完整、两种奖励中任一未决：整组不进入优化，不补零、不仅保留高分。确证严重违规且两种奖励均确定的轨迹允许参与训练。独立用户模拟器异常、judge 未决需要在报告中继续分析；小规模校准并不等于独立人工金标。训练准入写在新 round receipt，不篡改旧评估器 training_approved。

采样服务退出后，更新进程加载一份 BF16 基座，两套 LoRA adapter；冻结 reference，重算每个真实 completion token 的 reference logprob。仅 actor 可训练，关闭 LoRA dropout，梯度检查点降低显存；以实际生成 prompt/comp 为准，不重新 tokenize。截去输入末 token，取最后 C 个预测位置、预测 C 个 completion token；分块 FP32 logsumexp，避免完整序列词表 logits。

每组 advantage=(r-mean)/(population_std+1e-8)。同 episode 所有代理动作使用同一 episode advantage。逐 token 损失：
`-min(ratio*A, clip(ratio,1-eps,1+eps)*A)+beta*(exp(logp_ref-logp_new)-(logp_ref-logp_new)-1)`。
ratio=exp(logp_new-logp_old)。组内各轨迹等权，每条轨迹内的代理 token 等权，组间等权。按整个采样批聚合梯度后裁剪（max norm=1）、更新。旧策略、reference 概率、优势在两个 PPO epoch 内固定。下一轮才用最新 Actor 重采样。如果同批没有任何非零奖励方差组，不更新，保存原因；同批其他有信号时，零方差组的策略项为零，KL 项仍有效。两组尝试预算相同，但实际可用组、非零方差组、更新次数可能不同，必须报告，不能声称完全相同优化步数。

## 运行方式

Windows 项目根目录内安装脚本并执行：
`python -X utf8 scripts/prepare_carl_grpo_v1.py --output "$HOME/Downloads/CARL_grpo_second_rental_upload_v1.zip"`。
该操作无需 torch/GPU/API，运行标准库测试、检查昨日 8 条真实采样与环境消息对齐、冻结计划并打包增量文件（包含评估器 V1.3）。默认 24 条计划；可在计划首次生成前以 --tasks-per-category 2/3/4 调整；计划不自动覆盖。

已有 AutoDL 项目内展开云端增量包，保留原 SFT adapter 与基座模型。第一次云端先执行：
```bash
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CARL_MODEL_DIR=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
python scripts/run_carl_grpo_v1.py --model "$CARL_MODEL_DIR" --stage preflight
```
配置 DeepSeek API Key（不写入代码或日志），随后只启动 pilot：
```bash
mkdir -p logs/grpo/v1
set -o pipefail
python -u scripts/run_carl_grpo_v1.py --model "$CARL_MODEL_DIR" --stage pilot --arm D --train --allow-api 2>&1 | tee -a logs/grpo/v1/pilot_all.log
```
先做 PyTorch CPU 真实梯度/裁剪/KL/token 对齐单测，再开始在线采样。成功必须核对 update_report: max_actor_parameter_delta>0、reference_unchanged=true、old logprob 重放符合旧预实验容差、loss/grad 有限；保存显存峰值和两次优化日志。如果没有真实更新或异常，不开始正式训练。正式阶段需要 pilot 完成并单独显式 --approve-formal；不在首次 pilot 自动连跑。一次从原 SFT 独立启动 C 与 D（--stage formal --arm both --approve-formal --train --allow-api），需事先批准预算。

## 中断与保留

实验保存于 results/grpo/v1/{pilot_D,formal_C,formal_D}/round_XXX；日志位于 logs/grpo/v1。每轮保存独立 rollout、capture、评估、judge 原始响应、奖励准入、manifest、old/ref token 概率、optimizer state、Actor adapter、loss/grad/KL/clip fraction 日志和参数改变量。旧轨迹、SFT、历史报告不改写。已完成的回合使用 --resume 复用，不重复 API；遇到未记录完的采样只允许明确 --resume --retry-interrupted，保留旧目录，可能增加费用；若有 checkpoint.partial 需人工核实和归档，不默默覆盖。环境链路失败先停止，已记录失败保留，resume 时该样本所在组失效。服务动态端口、只监听本机、退出后再训练，不使用 tmux。

## 仍需确认的内容

本地标准库及源码编译检查可以运行；PyTorch CPU 和单卡 GPU 端到端实际梯度和显存还没有执行，必须由本轮真实 pilot 确认。当前实现是单卡顺序采样、逐轮重新装载策略与优化模型的可审计实现，不是 vLLM/多卡高吞吐系统。语义模型不是人工金标，评估输出预算仍可能耗尽。不要把未通过的样本当作零奖励，也不要将小规模 pilot 结果写成正式 GRPO 性能提升。
