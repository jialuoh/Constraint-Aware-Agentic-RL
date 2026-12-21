# CARL 最终评估（第四阶段；可复用现有 GPU 实例）

本阶段不训练，不选择表现最好的模型/seed，不修改冻结评估器与奖励。冻结全部七个模型与统一测试配置，先运行20条独立 custom_test（140条）；官方外部 retail/test 40条独立报告，另接原生 evaluator。两套任务不混合，不将自建契约得分称为官方 tau2 pass rate。
所有模型使用相同 Qwen3-4B-Instruct-2507 基座、原 SFT runtime profile/16工具 schema、16k上下文、1024 max new tokens、100 环境 steps、10 max errors、greedy temperature=0、seed=42、tau2 DeepSeek flash 用户模拟（同冻结自建协议）。Greedy 与首次 base/SFT 验证一致；API侧不保证完全确定。20条测试每模型一次，训练 seed 和评估 seed 分开。确认的成功率以全部20条为分母，未知单列，也提供上下界；保留已证实严重违规的下界，不把未核验认为安全。语义 judge 仍然是 V1.3 未独立人工校准的候选标签，后续跨模型一致地人工审计，不按结果筛选或反向修改模型。
训练文件不动；两个只允许 custom_test 的独立入口复制原本的 runner 与 judge，仅改变 split/显式批准限制（以及固定 greedy），其他函数、提示词和评估逻辑一致。测试结果从不准入训练。

目录：
- scripts/run_carl_final_evaluation_v1.py（主控）
- scripts/run_carl_custom_test_episode_v1.py 与 judge_carl_custom_test_v1.py（明确的测试授权）
- scripts/carl_final_evaluation_core_v1.py（指标/配对统计）
- results/final_evaluation/v1/custom_test/<模型>/episodes/<task>/trial_1/...
- results/final_evaluation/v1/custom_test_summary.json
- logs/final_evaluation/v1/...
- 既往所有训练、验证、奖励、模型原目录不覆盖。

云端当前实例安装此增量 ZIP（项目根目录）。
```bash
cd /root/autodl-tmp/Constraint-Aware-Agentic-RL
source .venv/bin/activate
unzip -n /root/autodl-tmp/CARL_final_evaluation_upload_v1.zip
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CARL_MODEL_DIR=/root/autodl-tmp/models/Qwen3-4B-Instruct-2507
export DEEPSEEK_API_BASE=https://api.deepseek.com
mkdir -p logs/final_evaluation/v1
python tests/test_carl_final_evaluation_v1.py
python -u scripts/run_carl_final_evaluation_v1.py --model "$CARL_MODEL_DIR" --stage preflight
```
预检读取冻结计划、三个新训练 run summary、历史汇总、全部7个 final actor adapter 的签名、20条 task metadata/schema、空闲显存和磁盘。通过后单独配置 API Key：
```bash
read -rsp "DeepSeek API Key: " DEEPSEEK_API_KEY; echo; export DEEPSEEK_API_KEY
```
后台独立运行，避免 SSH 断开导致浪费；不依赖本地电脑。
```bash
nohup setsid -f .venv/bin/python -u scripts/run_carl_final_evaluation_v1.py --model "$CARL_MODEL_DIR" --stage custom-test --approve-test --allow-api </dev/null >> logs/final_evaluation/v1/custom_test_all.log 2>&1
tail -f logs/final_evaluation/v1/custom_test_all.log
```
核对实际 PID/PPID/SID/TTY 与日志。只有运行了上述明确许可命令才访问真实测试/API。中断时检查缓存及日志，在同一命令加 --resume；如存在未完成采样，明确加 --retry-interrupted 并保留原证据；已存完整 rollout/capture/评价不重复 API，judge 未决不自动重试，不将基础设施错误当作系统性模型失败。完成标志 CUSTOM TEST ALL COMPLETE。正式外部官方评估另行使用官方 evaluator。
