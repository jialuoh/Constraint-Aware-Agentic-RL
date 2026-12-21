# CARL 第三次租卡：双 seed 对照与严重违规门控消融

## 1. 冻结实验设计

第二次租卡的 formal_C、formal_D、pilot_D、原始 SFT、评估器 V1.3 和奖励 V4 保留不变。
本次只增加三个独立运行，均从 `results/first_rental/v1/sft_adapter/final` 开始，Actor 的优化器独立初始化，参考策略始终为冻结的原始 SFT。

| 顺序 | 新实验 | master seed | 奖励 |
|---|---|---:|---|
| 1 | formal_C_seed2 | 20361219 | 原 C：binary outcome |
| 2 | formal_D_seed2 | 20361219 | 原 D：完整 CARL V4 |
| 3 | formal_E_seed1 | 20261219 | E：若 D=-1 则 -1，否则原 C |

历史 C/D seed1 的 master seed 为 20261219。E 与历史 C/D seed1 使用相同 seed 公式及任务顺序；C/D seed2 彼此配对。不同策略生成的轨迹和用户模拟响应可不同；相同 seed 不等于完全确定的外部 API。
E 不引入进度分或有效性塑形，用于区分严重违规惩罚和更完整的奖励设计。C、D、E 均遵循原有完整组准入：两项原始奖励可判定，真实采样 token/环境消息对齐，负奖样本保留；任一轨迹不满足条件则整组不更新。组内零方差且本轮无其他有效学习信号时跳过更新。
各组使用同一 24 条 train roster（C1–C6 各4），每任务 4 条新 rollout，每轮2个任务，12轮/组，96次计划尝试/组，共288次。原始计划决定 lr=5e-6、clip=0.2、beta=0.02、每轮2次 PPO-style clipped GRPO 更新 epoch、max_context=16384、max_new_tokens=1024、temperature=1.0。保持原始 token loss/归一化及 KL，不新增 PPO Critic。
本次不重新 SFT、不调用验证/测试任务、不调整评估器、不使用新 bad case 训练、不自动启动后续评估。

## 2. 目录（均相对于既有项目根目录）

- `scripts/run_carl_third_rental_v1.py`：预检及三个实验连续运行。
- `scripts/carl_grpo_supplement_core_v1.py`：新增 E 组奖励；C/D 直接调用原核心。
- `scripts/train_carl_grpo_update_e_v1.py`：E 专用更新器，仅替换奖励 receipt 入口；原 C/D 更新器不改。
- `scripts/pack_carl_third_rental_results_v1.py`：结果归档。
- `tests/test_carl_grpo_supplement_v1.py`：离线回归。
- `docs/experiments/carl_grpo_third_rental_plan_v1.json`：增量冻结计划。
- `results/grpo/v1/formal_C_seed2`、`formal_D_seed2`、`formal_E_seed1`：独立 launch、逐轮真实轨迹、评估、奖励、manifest、checkpoint、汇总。
- `results/grpo/v1/third_rental/suite_summary.json`：三组最终状态。
- `logs/grpo/v1/formal_C_seed2`、`formal_D_seed2`、`formal_E_seed1`：逐轮日志。
- `logs/grpo/v1/third_rental_all.log`：总终端日志。

原 `formal_C`、`formal_D`、`pilot_D` 保留。不能删除上一轮 checkpoint 或重建原冻结计划以绕过预检。

## 3. 本地 Windows PowerShell

在现有项目根目录解压新增 ZIP（只含新增文件）。无需本地 GPU、API 或依赖升级。

```powershell
cd "$HOME\Downloads\Constraint-Aware-Agentic-RL"
.\.venv\Scripts\Activate.ps1
Expand-Archive -LiteralPath "$HOME\Downloads\CARL_grpo_third_rental_upload_v1.zip" -DestinationPath (Get-Location).Path -Force
python -X utf8 .\scripts\run_carl_third_rental_v1.py --stage local-check
```

通过后，按 AutoDL 本次 SSH 登录指令更新 VSCode Remote-SSH；在本地 PowerShell 用对应端口、地址将同一 ZIP scp 到 /root/autodl-tmp/。不要在已经连接的 Linux 终端执行本地 PowerShell 命令，也不要另建一份项目。

## 4. 云端（原实例，4090 单卡，已有模型和虚拟环境）

在 VSCode 远程 Bash 终端中：

```bash
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
source .venv/bin/activate
unzip -n /root/autodl-tmp/CARL_grpo_third_rental_upload_v1.zip
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CARL_MODEL_DIR=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
export DEEPSEEK_API_BASE=https://api.deepseek.com
mkdir -p logs/grpo/v1
set -o pipefail
python -u scripts/run_carl_third_rental_v1.py --stage preflight --model "$CARL_MODEL_DIR" 2>&1 | tee -a logs/grpo/v1/third_rental_preflight.log
```

预检要求原冻结文件及三个历史实验汇总、最终 adapter 哈希一致，模型分片存在；PyTorch 2.8.0+cu128、Transformers 4.55.4、PEFT 0.17.1、Accelerate 1.10.1、4090 单卡具备 BF16、CUDA 空闲显存至少22 GiB。初始数据盘保守要求19.28 GiB 空闲。若不足，先检查已核验并本地备份的重复压缩包，不要删除旧训练结果和模型。

出现 THIRD RENTAL PREFLIGHT PASSED 后，单独输入以下命令（输入 key 时不回显；不要把 key 写进脚本、聊天或日志）：

```bash
read -rsp "DeepSeek API Key: " DEEPSEEK_API_KEY; echo; export DEEPSEEK_API_KEY
```

再运行 **一条连续训练命令**：

```bash
python -u scripts/run_carl_third_rental_v1.py --stage train --model "$CARL_MODEL_DIR" --train --allow-api 2>&1 | tee -a logs/grpo/v1/third_rental_all.log
```

C seed2 完成后自动开始 D seed2，再自动 E seed1；前台运行，不使用 tmux/nohup。基础设施异常会停止，不强行开始下一组；正常的不准入或零方差组按原规则记录和跳过。所有完成后打印 THIRD RENTAL ALL COMPLETE。只有用户保持远程前台连接、实例保持开机时才可依赖连续执行。

中断后检查最后日志和具体目录；重新配置环境与 API key，将上面训练命令加 `--resume`。已完成组和已完成轨迹会按保存证据继续，不重复采样。若程序明确要求 `--retry-interrupted`，先审计再加该参数；未完成的轨迹移入 interrupted 目录保留。若提示 checkpoint.partial，先人工检查，禁止直接覆盖、删除或自动继续。不要把旧 C/D 结果改名当作新实验。

## 5. 完成后的归档（不在训练后自动执行）

优先传回分析包和最终权重包。完整归档包括中间 optimizer 和权重，体积可能很大，可以在无卡开机模式后生成/传输，先确认空闲空间。所有归档均使用既有项目相对路径，防止解压出现重复项目层级；不包含基座权重或密钥。

```bash
python scripts/pack_carl_third_rental_results_v1.py --kind analysis --output /root/autodl-tmp/CARL_third_rental_analysis_v1.tar.gz
python scripts/pack_carl_third_rental_results_v1.py --kind final --output /root/autodl-tmp/CARL_third_rental_final_v1.tar.gz
```

完整备份可选 `--kind full --output /root/autodl-tmp/CARL_third_rental_results_v1.tar.gz`。
打包器完成后打印字节数和 SHA256。不要传输仍在生成的文件；本地比对 SHA256 无误再解压。日志和原始结果的完整备份保留在云端，直到本地传输校验完成。

## 6. 本次准备阶段的测试边界

8 项离线单元测试、模拟全部 36 轮/288 个计划尝试、完成后续跑不重采样/更新；历史 C/D 48 个 group receipt 重算无漂移；E 更新器读取真实历史 C/D 164 条已准入轨迹（1326 个模型请求、126676 个采样 token），通过原始哈希和消息对齐校验。本阶段不调用 API、不做真实 GPU 更新；真实云端预检和新实验由上述命令执行。两 seed 只能提供有限的稳定性证据，不宣称统计显著性。
