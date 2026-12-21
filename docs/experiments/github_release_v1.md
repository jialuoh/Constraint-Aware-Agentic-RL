# GitHub 发布清单

建议发布代码、冻结计划、证据摘要及可单独复算的结果。原始研究目录同时保留了开发过程和数 GB 的训练归档，不能直接整体上传。本次未在项目根目录初始化 Git、创建提交、添加 remote 或推送。

## 候选范围

[.gitignore](../../.gitignore) 从根目录默认排除，再逐项放行。下表对应当前候选快照，实际文件以该规则和最终复核为准。未列入的新增文件一般不会自动出现在 Git 中。新增代码或图表时同步审查放行规则。

| 路径 | 数量 | 范围 |
| --- | ---: | --- |
| 根目录 | 6 | README、.gitignore、.gitattributes、pytest.ini、两份 requirements |
| scripts/ | 42 | 合成与契约、候选整理、模型和交互、评估、训练、测试、绘图、四个 verify 入口及上游兼容补丁 |
| src/constraint_aware_agentic_rl/ | 6 | 早期独立约束检查组件。正式计分使用 scripts 下的冻结评估器 |
| tests/ | 15 | pytest 配置辅助和离线测试模块，含历史冻结测试 |
| docs/experiments/ | 17 | 四份计划、五份历史阶段说明、正式实验报告、审计与技术附录、复现和发布说明、上游许可 |
| docs/figures/carl_v1/ | 12 | 六个实验图，各有 PNG 与 PDF |
| results/public_summary/v1/ | 13 | 数据说明、11 个 CSV 和 1 个评分压力测试 JSON |
| results/offline_analysis/ | 3 | 只保留分析、失败分类、评分压力测试的 Python 源文件，保留原相对路径 |

共 114 个候选文件。训练代码和历史清单存在逐文件 SHA-256 依赖。[.gitattributes](../../.gitattributes) 保留原始换行，另对 shell 和 patch 使用 LF。请勿对历史脚本批量运行格式化或换行转换。已纳入上游兼容改动的 [patch](../../scripts/patches/tau2_mixed_message.patch)，不嵌套整个上游 Git 仓库。

## 本地保留

- `_upstream/`、`data/`、`docs/dataset/`、`docs/evaluation/` 等原始任务、数据库、身份信息、订单、合同与人工审阅材料。公开 roster 仅含来源组、任务标识、类别、划分和选用标记。个别单测有示例邮箱及模拟订单，示范编辑脚本包含少量任务文本片段和商品规格。
- `results/sft_candidates/`、`results/sft/`、`results/rollouts/`、`results/evaluation/`、`results/first_rental/`、`results/grpo/`、`results/final_evaluation/`、`results/final_analysis/` 和未明确放行的分析输出。包括完整消息、policy capture、judge 响应、DB 快照、手工案例和中断记录。
- 基座、tokenizer、LoRA、Trainer、optimizer、scheduler、RNG 状态和所有归档包，尤其根目录的 `CARL_*rental*.tar.gz`。本地及云端备份保留，不以 Git LFS 代替敏感性审查。
- `.env*`、密钥、日志、编辑器配置、虚拟环境、缓存、临时文件和 `.bak`。早期 pilot、一次性修复脚本、重复包和旧奖励实现仍在原位置，本次未批量删除或移动。

## 发布前检查

根目录目前没有 `.git`，无本项目分支、提交历史、已跟踪文件或 remote 可供核对。上游自己的 Git 状态不能替代项目历史。若另有带真实提交历史的仓库，应在原仓库中核对差异，不要用此快照覆盖已有历史。忽略规则对已经跟踪的文件无效。

本次用临时 Git 元数据读取当前工作树的放行结果，将候选文件复制到临时目录做验证。已按路径、文件类型、大小和常见凭据模式检查候选内容，未检出可用密钥。该检查不能排除所有秘密，不覆盖未知历史、云端副本或压缩包内任意内容。示例邮箱使用保留示例域名，`carl-local-only` 是本地兼容服务的占位值。

若后续在真实 Git 仓库中准备提交，以下只读命令可复查候选、已跟踪的忽略文件及暂存范围。首次提交前仍需人工决定公开范围和许可。

```bash
git status --short --untracked-files=all
git ls-files --cached --others --exclude-standard
git ls-files --cached --ignored --exclude-standard
git diff --cached --stat
git diff --cached --check
```

## 上游与许可

实际环境来自 [amazon-agi/tau2-bench-verified](https://github.com/amazon-agi/tau2-bench-verified/tree/864350a8971a8f8ee9e7b8472e2edc380a806b0c)，本地 [MIT 许可原文](tau2_LICENSE.txt) 保留 Sierra Research 的版权和许可声明。上游 README 请求同时引用 [τ²-Bench](https://arxiv.org/abs/2506.07982) 和 [SABER / Verified](https://arxiv.org/abs/2512.07850)。未打包上游完整代码或数据库。若以后增加上游材料，应一并核对再分发条款。

[Qwen3-4B-Instruct-2507 模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 标注 Apache-2.0，当前范围不含基座与 adapter。外部模拟器和 judge 的原始响应也未放行。本文不替项目所有者授予 CARL 源码或数据许可。公开前由作者决定原创部分的 LICENSE 及后续是否另行公开脱敏数据。本次没有擅自选定许可证。

## 后续补充（2026-12-21）

在首次提交的 115 个公开文件（含原创 LICENSE）基础上，新增 8 个公开文件：训练阶段报告、两张聚合 CSV、独立绘图脚本及两组 PNG/PDF。若无其他增删，公开文件总数为 123。新增数据均为聚合结果，在原训练和评估记录上离线复算；历史冻结文件、数据排除规则及许可边界不变。旧表的 114 个文件是初次审计、添加 LICENSE 之前的候选快照。

见 [training_behavior_v1.md](training_behavior_v1.md)。
