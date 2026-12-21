# CARL 最终评估（冻结，不训练）
- 单卡 RTX4090；共 7 个模型，各 20 个自建 holdout + 40 个原生 official Retail test，共 420 条。每项一条 greedy，seed 42，上下文 16384，输出 1024，最多 100 steps。
- 顺序：全部 custom_test，再全部 official_test。每一模型始终使用其冻结 adapter；不加载优化器、不更新参数。两套指标不混算。
- 自建使用原 CARL v1.3 评估器；原生使用已冻结 Tau2 evaluate_simulation、ALL、solo_mode=False、domain=retail。若原生任务激活 WIP NL assertions，预检会停止，等待审核其配置，不擅自替换或去除。
- official: full-roster success=reward==1 的数量/40；另列原生 reward 均值（可评分）、未知、上下文预算耗尽、完整性及成对差异。自建单独保留严格成功、结果成功、约束、未决和奖励。复核未决不能当作已验证安全。
- 原始轨迹、捕获、评估及逐任务 summary 均落盘；不重跑已经完成的任务。异常保留证据后停止，显式 --resume 从已完成任务恢复；只有确需重采时再用 --retry-interrupted，旧尝试归档。预检不调用 API、不推理。
- 安全暂停：另一终端 touch results/final_evaluation/v1/PAUSE_REQUESTED；等待主日志出现 PAUSED SAFELY 和状态 paused，确认主进程退出后才可关闭实例。它会等当前任务完成评估才退出，不是立即强杀。恢复：删除这一控制文件，再以 --resume 运行相同命令。不要删实验目录。
- 新增文件不修改任何训练脚本、旧结果和自建测试包。总结果 results/final_evaluation/v1/all_tests_summary.json；进度 suite_status.json；完整日志 logs/final_evaluation/v1。
- CPU 单测可运行：python -X utf8 tests/test_carl_final_evaluation_v1.py；python -X utf8 tests/test_carl_final_suite_v1.py。
- 最终模型质量比较、奖励投机、bad case 分析、统计及人工复核在完整实验结束后离线开展，不额外训练、避免持出集驱动调参。
