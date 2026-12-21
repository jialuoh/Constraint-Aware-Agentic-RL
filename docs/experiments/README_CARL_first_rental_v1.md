# CARL 第一次租卡执行手册 V1

## 本次范围

固定模型：Qwen/Qwen3-4B-Instruct-2507（非 Thinking）。单张 RTX 4090 24GB，BF16；
第一次以 Hugging Face Transformers + PEFT 串行推理/训练，不安装 vLLM、AReaL 或其他分布式框架。
这是首轮可复现的工程路线，不是正式 GRPO 框架选型的最终结论。

| 阶段 | 工作量 | 粗略耗时（不含异常） |
|---|---:|---:|
| 环境安装、模型下载、Tokenizer 审计 | 83 条 / 668 监督轮次 | 20–60 分钟（取决于网络；可在无卡模式提前做） |
| Base 冒烟测试 + 验证集 | 6 + 20 回合 | 45–120 分钟 |
| SFT | 83 条完整轨迹，2 epoch，LoRA rank16 | 30–150 分钟 |
| SFT 验证集 | 20 回合 | 40–100 分钟 |
| GRPO I/O 冒烟测试 | 2 训练任务 × 4 回合，逐代生成 token/logprob | 20–60 分钟 |
| 汇总及下载 | 保存全部结果和日志 | 5–20 分钟 |

预算先预留约 6–8 小时，按小时计费时不用提前锁定；顺利时约 3–6 小时。
这些是工程预算估计，不是实测，实际由生成 token 数、API 等待、GPU 核心性能及序列长度决定。
如果推理或网络慢，可能超过 8 小时；各阶段可独立继续。54 个新增交互回合的用户模拟器为多轮 API，
语义判定每个回合至多一次自动尝试（有原始响应/失败标记即不盲目重试）。

**本次不会正式运行 C/D 两组强化学习，也不批准在线 RL。** 只检查实际 SFT 策略的 2 组采样、
Old/Reference Log Probability、组内奖励标准差、Advantage、独立合成数值梯度单测。
当前 Reward V4 的语义判定未充分校准，未决不按零分或安全处理；保留严重违规证据。
不运行 custom_test 和外部官方 40 条测试，不用验证集训练。

## 一、Windows：一次性打包

在已激活本地虚拟环境的原项目根目录：

```powershell
cd "$HOME\Downloads\Constraint-Aware-Agentic-RL"
Expand-Archive -LiteralPath "$HOME\Downloads\CARL_first_rental_scripts_v1.zip" -DestinationPath (Get-Location).Path -Force
python .\scripts\pack_carl_first_rental_v1.py --output "$HOME\Downloads\CARL_first_rental_upload_v1.zip"
```

脚本包本身只包含新增脚本、手册和标准库单测；真正的上传包是第二个 ZIP，包含用户已经生成的 83 条训练轨迹、
Runtime Profile、冻结契约/数据、实际安装的 V1.2 评估器及本地 Tau2 源码/数据。
不会打包历史大批教师轨迹、虚拟环境、.env 或 API 密钥。打包脚本先校验现有关键文件和冻结数据。
若报缺文件、哈希/补丁不匹配，请停止并查看报错，不能用旧版项目 ZIP 覆盖。

## 二、云端：准备环境（可无卡开机时先做）

建议镜像 Python 3.12 + CUDA PyTorch 2.6 或更高兼容版本；已知原项目使用 Python 3.12。
优先选择云端预装 CUDA PyTorch 镜像，避免重新下载 PyTorch。GPU 训练需要 BF16。
系统盘之外建议至少预留 25–35 GB 可用磁盘空间，模型权重本身约 8 GB，另需环境/缓存和 checkpoint。

把 CARL_first_rental_upload_v1.zip 上传到 /root/autodl-tmp；然后在 Bash 执行：

```bash
cd /root/autodl-tmp
mkdir -p Constraint-Aware-Agentic-RL
unzip -n CARL_first_rental_upload_v1.zip -d Constraint-Aware-Agentic-RL
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
bash scripts/setup_carl_cloud_v1.sh
source .venv/bin/activate
mkdir -p logs/first_rental/v1
export HF_HOME=/root/autodl-tmp/hf_cache
export CARL_MODEL_DIR=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
set -o pipefail
python scripts/download_carl_model_v1.py --output "$CARL_MODEL_DIR" 2>&1 | tee -a logs/first_rental/v1/model_download.log
python scripts/run_carl_first_rental_v1.py --model "$CARL_MODEL_DIR" --stage preflight 2>&1 | tee -a logs/first_rental/v1/preflight.log
```

setup 脚本使用镜像已有 CUDA Torch、新建项目 .venv（继承镜像系统包），安装实际 Tau2 与固定的 Transformers 4.55.4、
PEFT 0.17.1、Accelerate 1.10.1，不故意重装 Torch。若 pip 报依赖冲突，停止检查，勿继续租卡空等。
下载脚本保存 HF 仓库 commit；重复启动使用同一版本。
预检必须完成 83 条轨迹的原生模板与精确 assistant-only labels 校验；不调用模型 API，不训练，不访问测试集。
默认最大上下文 16384；实际若有更长轨迹或边界校验不通过，不截断、不切换模型，需分析。

## 三、启动单 GPU，连续执行

优先在 tmux 或等效持久终端执行，防止 SSH 断开。若学校/云实例不提供 tmux，在稳定的 SSH/VSCode 终端执行。
继续使用同一个项目和 .venv。API key 输入不会回显，也不保存到命令历史或项目：

```bash
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
source .venv/bin/activate
export CARL_MODEL_DIR=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
export DEEPSEEK_API_BASE=https://api.deepseek.com
read -rsp 'DeepSeek API Key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
nvidia-smi
set -o pipefail
python scripts/run_carl_first_rental_v1.py --model "$CARL_MODEL_DIR" --stage all --allow-api 2>&1 | tee -a logs/first_rental/v1/first_rental_all.log
```

严格顺序：Base 六类训练任务冒烟 → Base 20 验证 → 关闭推理服务释放显存 → SFT 83×2 →
加载同一基座和 SFT Adapter → SFT 20 验证 → 8 条 GRPO 冒烟轨迹 → 关闭服务 →
加载冻结 SFT 计算参考 logprob 并核验。Base 和 SFT 的模型推理仅 localhost；用户模拟器和语义判定使用 DeepSeek。
SFT 未使用验证/测试；序列长度最长者先做无参数更新的前向反向显存检查。
无偷偷更改模型、标注、评估器、奖励权重；各阶段生成的评估保存到独立目录。

## 四、异常与断点

若中断，可以重复原指令：已完成轨迹与评估复用；成功 SFT adapter 不重复训练。对不完整回合默认停止，
确认需要重采后加 `--retry-incomplete`，旧异常证据移入 failed_attempts，不覆盖；
可能新增 API 费用。若 SFT 中断但产生标准 Trainer checkpoint，加 `--resume-sft`。
如果尚未产生 checkpoint，只能人工确认后将不完整 sft_adapter 目录移走，再运行 SFT；
不要随便删除结果或伪造完成标志。

可单独运行以下 --stage 值：
- preflight（无 API/训练）
- base（6 + 20）
- sft（无需 API）
- sft-eval（20）
- grpo-smoke（8 + I/O 核验）
- all（按顺序全部）

除 preflight 和 sft 外需 `--allow-api`。不同阶段必须使用同一 model、seed 和 max-context。
脚本锁定源文件/模型 commit，防止实验中途篡改版本。
已经成功保存轨迹但未完成语义判定时保留 unknown；原始 judge JSON 和失败日志均保存，
不重新生成教师轨迹、不使用错误奖励训练。AI 判定涉及的结果是**待校准的验证结果**，不能当成最终实验结论。

若 4090 的最长序列显存检查 OOM，停止并保留日志；不要无提示截断。
更大显存单卡（48GB/80GB）优先于直接上多卡。首轮 HF 参考实现的吞吐低于生产高性能推理，不宣称分布式优势。

## 五、结束租卡前保存

```bash
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
tar -czf /root/autodl-tmp/CARL_first_rental_results_v1.tar.gz \
  results/first_rental/v1 logs/first_rental/v1 results/sft/v1/sft_tokenization_audit_v1.json
ls -lh /root/autodl-tmp/CARL_first_rental_results_v1.tar.gz
```

将这个结果包下载到本机，先确认下载完成再关机/释放实例。模型目录不必反复下载到本地；
需要保留云端数据盘以复用后续同一模型。重点结果：
- base_smoke_summary.json（基础链路）
- base_validation_summary.json、sft_validation_summary.json、base_vs_sft_validation_v1.json（验证对照）
- sft_adapter/final（Adapter）及训练 checkpoint/训练配置
- grpo_smoke（8 条实际轨迹、原生生成 token、旧策略 logprob）
- grpo_io_smoke_report.json（固定 SFT Reference Logprob 和组内奖励诊断；非正式训练）
- logs/first_rental/v1（全量日志、环境版本）
- 每个回合的 DB 前后快照、评估、奖励、语义候选与状态

## 测试状态

包内新增 Python 文件已做静态编译与原生工具调用解析/固定提示词 5 个 CPU 单测，Bash 脚本语法已检查。
本机真实 83 条 SFT 数据在用户 Windows 项目中；本执行环境没有这些生成的数据和 GPU、Torch/Tau2 运行依赖。
因此尚未在真实 Qwen3 权重和当前 Tau2 环境运行过，不能宣称整条 GPU 流水线已验证。
第一阶段专门设置预检和冒烟停机门槛，避免在错误模型或错误格式下继续消耗租卡与 API 额度。
