# CARL V1 复现与代码索引

在项目根目录运行。公开快照可以复核表格、计算奖励组统计、重绘图表和运行离线单测。完整归档另可复查真实轨迹、冻结语义判定和检查点。重新采样需要外部服务，不能期待逐字重现。

## 公开快照

使用 Python 3.12。Windows 可把 `python` 换成 `.\.venv\Scripts\python.exe`，Linux 可用 `.venv/bin/python`。先用标准库检查数据，再按需安装绘图和测试依赖。请保留 Python 断言，不使用 `-O`。

```bash
python scripts/verify_carl_results_v1.py
python scripts/verify_carl_grpo_v1.py --public-only
python -m pip install -r requirements.txt
python -X utf8 -m pytest -q
python scripts/plot_carl_results_v1.py
```

第一条重算双侧 exact McNemar 和 Holm，核对两套固定分母、错误计数与 102 个完整组的 C/D/E 和固定 λ 扫描。第二条检查 5 个 run、60 个轮次、96 个实际 epoch 的公开记录。公开表不含逐任务测试判定，配对的原始 ID 对齐只能用本地归档重核。绘图读取 [public_summary/v1](../../results/public_summary/v1/README.md)，默认写入 `docs/figures/carl_v1`。可用 `--output` 指向临时目录。

测试入口限定为 `tests/`。缺少原始轨迹、DB 的集成测试会跳过，缺少 tau2 时额外排除 4 个依赖它的早期模块。Windows 测试环境仅为导入 Linux 主控提供空的 fcntl 模块，未模拟成功加锁，真实主控仍要求 Linux。模拟调度测试会在临时目录写入数百条回执，需要一些时间。不要运行 `scripts/test_*.py` 通配符，早期文件含外部服务探测脚本。

## 完整本地归档

以下检查不训练、不发起在线交互、不覆盖原有实验目录。建议先运行默认项，再运行带额外依赖或较大文件读取量的选项。

```bash
python -B -X utf8 scripts/verify_carl_data_v1.py
python -B -X utf8 scripts/verify_carl_data_v1.py --tokens
python -B -X utf8 scripts/verify_carl_grpo_v1.py --full-checkpoints
python -B -X utf8 scripts/verify_carl_evaluator_v1.py
python -B -X utf8 scripts/verify_carl_results_v1.py --archive
```

| 入口 | 必需的本地证据 | 检查边界 |
| --- | --- | --- |
| [data](../../scripts/verify_carl_data_v1.py) | 上游 retail、docs/dataset 与 evaluation、SFT 轨迹及来源、首轮与最终清单、SFT 检查点 | 内存重建合成任务和契约、实体隔离、示范转换与公开 roster。tokens 额外需要归档 tokenizer、Jinja2 和 tokenizers |
| [grpo](../../scripts/verify_carl_grpo_v1.py) | SFT final、第二期 analysis 压缩包、第三期展开记录和最终 adapter | group receipt、采样与概率结构、更新和签名。full-checkpoints 额外流式读取约 7 GB 的第二期 results 压缩包，不反序列化 optimizer |
| [evaluator](../../scripts/verify_carl_evaluator_v1.py) | 冻结 tau2、DB、契约、第二期 analysis 压缩包、第三期与最终评估展开目录 | 读取已保存的语义响应，隔离重放决策、DB 写入与原生 ALL。没有新 judge |
| [results](../../scripts/verify_carl_results_v1.py) | 完整 final_evaluation、冻结上游、第二期 analysis 包和 results/final_analysis/v1/CARL_offline_evidence_v1.zip | 比对 420 条记录及哈希、原任务配对，临时目录内调用历史离线脚本，重建 8 张 CSV、压力测试 JSON 和匿名奖励向量 |

第二期指根目录的 `CARL_second_rental_analysis_v1.tar.gz` 与 `CARL_second_rental_results_v1.tar.gz`。C1、D1 和 pilot 在包内，C2、D2、E1 的分析记录已在 `results/grpo/v1/` 展开。第三期缺少逐轮 optimizer 和中间 adapter，不能从现存最终权重恢复原始优化器状态。

## 环境与版本

| 用途 | 经核对的版本 |
| --- | --- |
| 本地检查 | Windows，Python 3.12.10，NumPy 2.5.5，Matplotlib 3.11.2，pytest 9.2.0。模板复核用 Jinja2 3.1.6、tokenizers 0.23.3 |
| 历史训练 | Linux，单卡 RTX 4090，Python 3.12.3，torch 2.8.0+cu128，Transformers 4.55.4，PEFT 0.17.1，Accelerate 1.10.1，tokenizers 0.21.4 |
| 基座 | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)，revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| 上游 | [amazon-agi/tau2-bench-verified](https://github.com/amazon-agi/tau2-bench-verified/tree/864350a8971a8f8ee9e7b8472e2edc380a806b0c)，HEAD `864350a8971a8f8ee9e7b8472e2edc380a806b0c`，另有 mixed-message 兼容补丁 |
| 服务 | 用户模拟与语义复核为 deepseek-flash，外部服务版本和实际回复无法完全锁定。API 凭据从环境读取 |

[requirements.txt](../../requirements.txt) 用于本地检查。[requirements-train.txt](../../requirements-train.txt) 根据首轮环境日志和 pip freeze 提取主要训练依赖，与 CPU 依赖分开使用。它不包含所有传递依赖。历史的 `setup_carl_cloud_v1.sh` 假设已有 CUDA PyTorch，单独执行不会固定所有包。本次没有从公网重新安装或验证全新 Linux 镜像。

以下命令只供准备**新的独立 Linux 环境**时参考，涉及联网和下载。已有上游工作树请先检查 HEAD 和 diff，避免对已修改文件再次打补丁。先准备匹配的 Python 与 CUDA PyTorch，再安装其余依赖。

```bash
git clone https://github.com/amazon-agi/tau2-bench-verified.git _upstream/tau2-bench-verified
git -C _upstream/tau2-bench-verified checkout --detach 864350a8971a8f8ee9e7b8472e2edc380a806b0c
git -C _upstream/tau2-bench-verified apply ../../scripts/patches/tau2_mixed_message.patch
python -m pip install -e ./_upstream/tau2-bench-verified -r requirements-train.txt
python scripts/download_carl_model_v1.py --output ./models/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
```

检查 `TAU2_DATA_DIR` 未指向其他数据副本。上游文件在不同操作系统上的换行可能影响哈希，先对照[源数据摘要](data_and_sft_v1.md)。基座下载后在训练主控中使用本地模型目录和 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。测试用模拟器和 judge 仍需独立服务。不要将凭据写进命令历史、配置文件或日志示例。

## 数据流和历史入口

| 阶段 | 代码 | 输入与输出 |
| --- | --- | --- |
| 任务与契约 | [生成合成任务](../../scripts/build_synthetic_task_records_v1.py) · [构建契约](../../scripts/build_carl_evaluation_contracts_v1.py) | 来源组规划和 DB → 合成记录，合并官方种子和受控变体 → 140 个评估契约 |
| 示范 | [第一轮整理](../../scripts/prepare_carl_sft_stage1_v1.py) · [最终整理](../../scripts/prepare_carl_sft_final_v1.py) | 已复核候选及固定编辑计划 → 83 条多轮示范、模板与监督轮次 |
| SFT 与预实验 | [首轮主控](../../scripts/run_carl_first_rental_v1.py) · [成功版本训练器](../../scripts/train_carl_sft_cloud_v1.py) | 原始 SFT adapter、验证、I/O smoke。主控传入 16,384，训练器单独默认 8,192 不足以容纳最长样本 |
| 采样与评分 | [本地策略](../../scripts/carl_local_policy_v1.py) · [评估器](../../scripts/evaluate_carl_rollout_v1.py) · [V4](../../scripts/carl_reward_v4_core.py) | rollout、capture、语义响应和评估报告 → 轨迹回执 |
| 正式训练 | [C/D](../../scripts/run_carl_grpo_v1.py) · [更新器](../../scripts/train_carl_grpo_update_v1.py) · [第二 seed 与 E](../../scripts/run_carl_third_rental_v1.py) · [E 更新器](../../scripts/train_carl_grpo_update_e_v1.py) | 同一 SFT 起点 → 轮次 manifest、更新报告、检查点、run_summary |
| 最终测试 | [双测试主控](../../scripts/run_carl_final_suite_v1.py) · [自建统计](../../scripts/carl_final_evaluation_core_v1.py) · [原生入口](../../scripts/run_carl_official_test_episode_v1.py) | 七个模型、两套固定名单 → 420 条摘要与评分证据 |
| 离线解释 | [配对与奖励重算](../../results/offline_analysis/v1/analyze_carl_offline_v1.py) · [失败分类](../../results/offline_analysis/bad_case_v2/analyze_carl_bad_cases_v2.py) · [评分压力测试](../../results/offline_analysis/v1/stress_carl_reward_v1.py) | 历史证据 → 汇总表，未新增策略交互 |

在线流程依次经过首轮 SFT 与验证、v1.3 复评、D pilot、C/D seed 1、C/D seed 2 和 E seed 1、最终双测试。真实训练或重新评估会产生费用，以上离线检查未进入这些阶段。各阶段的 `README_CARL_*.md` 是当时云端操作记录，保留原貌。路径、当时的许可状态、压缩包名与补丁先后顺序仅在历史环境下有意义。

冻结计划会校验文件字节、父计划、SFT 和历史摘要。首轮使用的评估器、语义复核和 reporting 模块为升级 v1.3 之前的版本，对应本地三个 `.before_grpo_eval_v1_3.bak`。后续正式训练才使用当前冻结源码。不能混用两期文件续跑。新训练得到的签名与原计划很可能不同，需另存新计划和结果，不能接到历史回执之后。完整从零训练仍依赖未公开的来源规划、评审材料和模型文件。
