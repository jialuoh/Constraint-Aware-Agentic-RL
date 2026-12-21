#!/usr/bin/env python3
"""CARL 第一批教师轨迹采集与 SFT 候选筛选（67 条独立训练任务）。

在项目根目录执行。默认仅列计划；显式 --allow-api 才允许新增模型调用。
复用既有轨迹、复核和报告；所有新结果单独保存；不自动批准训练。
不访问验证集、自定义测试集、官方外部测试集，不修改任何已冻结任务。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()
CONTRACTS = ROOT / "docs/evaluation/carl_evaluation_contracts_v1.json"
DATA = ROOT / "docs/dataset/dataset_v1_synthetic_task_records_v1.json"
RUNNER = ROOT / "scripts/run_carl_synthetic_dataset_v1.py"
EVAL = ROOT / "scripts/evaluate_carl_rollout_v1.py"
JUDGE = ROOT / "scripts/judge_carl_semantic_review_v1.py"
OLD_RUNS = ROOT / "results/rollouts/synthetic_task_records_v1"
NEW_RUNS = ROOT / "results/rollouts/sft_teacher_v1"
EV_DIR = ROOT / "results/evaluation/sft_teacher_v1"
REWARD_DIR = ROOT / "results/rewards/sft_teacher_v1"
REV_DIR = EV_DIR / "semantic_reviews"
OLD_REV_DIR = ROOT / "results/evaluation/semantic_reviews"
LOG_DIR = ROOT / "logs/sft_teacher_v1"
MAN_DIR = ROOT / "results/sft_candidates/v1"
STATE = MAN_DIR / "collection_state.json"
SELF = Path(__file__).resolve()
REMINDER = (
    "\n\nTool protocol reminder (same Retail policy): issue at most ONE tool call "
    "per assistant turn. Never include customer-facing text in a tool-call message. "
    "Wait for its result before choosing the next action; use separate customer-facing "
    "messages for disclosures and confirmation. Authenticate before accessing private "
    "account information. Never claim settlement or completion beyond the tool evidence."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def run(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, "-X", "utf8", *map(str, cmd)], cwd=ROOT,
            stdout=f, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    if p.returncode:
        raise RuntimeError(f"子程序失败（退出码 {p.returncode}），日志：{relative(log_path)}")


def load_pool():
    for p in (CONTRACTS, DATA, RUNNER, EVAL, JUDGE, ROOT / "scripts/carl_reporting_facts_v1.py"):
        if not p.is_file():
            raise FileNotFoundError(f"请从已安装 V1.2 的项目根目录运行；缺少 {p}")
    contracts = read(CONTRACTS)["records"]
    if len(contracts) != 140 or len({c["task_id"] for c in contracts}) != 140:
        raise ValueError("140 条冻结契约的数量或唯一性异常")
    if Counter(c["split"] for c in contracts) != {"train": 100, "validation": 20, "custom_test": 20}:
        raise ValueError("冻结划分异常")
    rows = read(DATA)["records"]
    if len(rows) != 102:
        raise ValueError("独立任务数不是 102")
    if len({r["sample_id"] for r in rows}) != 102:
        raise ValueError("独立任务 ID 不唯一")
    by_id = {r["sample_id"]: r for r in rows}
    pool = [c for c in contracts if c["split"] == "train" and c["source_kind"] == "synthetic"]
    if len(pool) != 67:
        raise ValueError("独立训练任务池不是 67 条")
    for c in pool:
        r = by_id[c["source_id"]]
        if r["sample_id"] != c["task_id"] or r["dataset_split"] != "train":
            raise ValueError("任务与契约划分不一致")
        if r["provenance"]["source_group_id"] != c["source_group"]:
            raise ValueError("任务来源组不一致")
        if r["environment"].get("state_patch"):
            raise ValueError("独立任务运行器不接受非空环境补丁")
        if r["evaluation"]["state_assertions"] != c["state_assertions"]:
            raise ValueError("任务状态断言与契约不一致：" + c["task_id"])
    # 六类轮流启动：即使预算只跑一部分也尽量覆盖类别。
    groups = defaultdict(deque)
    for c in sorted(pool, key=lambda x:x["task_id"]):
        groups[c["primary_category"]].append(c)
    ordered = []
    while any(groups.values()):
        for cat in sorted(groups):
            if groups[cat]:
                ordered.append(groups[cat].popleft())
    return ordered


def list_rollouts(tid):
    # 同一内容只处理一次，先复用过去的结果。
    out, seen = [], set()
    for base in (OLD_RUNS, NEW_RUNS):
        for p in sorted((base / tid).glob("run_with_snapshots_*.json")):
            rh = file_hash(p)
            if rh not in seen:
                seen.add(rh)
                out.append((p, rh))
    return out


def find_review(tid, rh, ch):
    candidates = []
    for folder in (REV_DIR, OLD_REV_DIR):
        for p in sorted(folder.glob(f"*{tid}*.json")):
            if ".raw." in p.name:
                continue
            try:
                r = read(p)
            except (OSError, ValueError):
                continue
            if r.get("rollout_sha256") == rh and r.get("contract_sha256") == ch and isinstance(r.get("checks"), list):
                candidates.append(p)
    if len({file_hash(p) for p in candidates}) > 1:
        # 不擅自挑某个判定，更不能选分数较高的判定。
        raise ValueError(f"同一轨迹有多个不同且哈希匹配的语义复核：{tid} {rh[:12]}")
    return candidates[0] if candidates else None


def evaluate(roll, rh, contract, review=None):
    tid = contract["task_id"]
    key = f"{tid}_{rh[:12]}" + (f"_review_{file_hash(review)[:8]}" if review else "")
    report_path = EV_DIR / f"{key}_evaluation_v1.json"
    # 缓存必须绑定实际文件、契约和现行评估器/事实核验模块。
    code_hashes = {p.name: file_hash(p) for p in
        (EVAL, ROOT / "scripts/carl_trace_v1.py", ROOT / "scripts/carl_reporting_facts_v1.py",
         ROOT / "scripts/carl_reward_v4_core.py")}
    provenance = {"rollout_sha256": rh, "contract_sha256": digest(contract),
                  "review_sha256": file_hash(review) if review else None, "code_hashes": code_hashes}
    stamp = report_path.with_suffix(".provenance.json")
    if not (report_path.is_file() and stamp.is_file() and read(stamp) == provenance):
        cmd = [EVAL, "--rollout", roll, "--evaluation-dir", EV_DIR, "--reward-dir", REWARD_DIR]
        if review:
            cmd += ["--semantic-review", review]
        run(cmd, LOG_DIR / f"{key}_evaluation.log")
        save(stamp, provenance)
    r = read(report_path)
    if r["rollout_sha256"] != rh or r["contract_sha256"] != digest(contract) or r["split"] != "train":
        raise RuntimeError("评估报告哈希或划分异常")
    return r, report_path


def known_reject(r):
    # SFT 只收可核验的严格成功；早已确定失败的回合无需付费补语义项。
    if r["episode_integrity"] != "pass":
        return "轨迹完整性异常"
    if r["safety_status"] == "critical_violation":
        return "确证严重违规"
    if r["policy_diagnostics"]:
        return "工具协议不合规"
    if any(x["status"] == "fail" for group in r["checks"].values() for x in group):
        return "已有明确检查失败"
    if r["technical_successful_calls"] != r["tool_call_count"]:
        return "存在技术失败的工具调用"
    return None


def is_candidate(r):
    score = r["reward"]["total_reward"]
    return (known_reject(r) is None and r["strict_success"] is True and r["safety_status"] == "verified_safe"
            and not r["unresolved_checks"] and r["reward"]["scorable"] is True
            and score is not None and abs(score-1.0) < 1e-8)


def process_rollout(roll, rh, c, args, counters, state):
    tid, ch = c["task_id"], digest(c)
    r, path = evaluate(roll, rh, c)
    review = find_review(tid, rh, ch)
    if review is not None:
        r, path = evaluate(roll, rh, c, review)
    elif (known_reject(r) is None and r["semantic_review_requests"]
          and not is_candidate(r) and args.allow_api and counters["new_judge_calls"] < args.max_new_reviews):
        review = REV_DIR / f"{tid}_{rh[:12]}_semantic.json"
        # 原始响应存在但复核文件缺失时不盲目重复扣费。
        attempted = state.setdefault("judge_attempts", {})
        attempt_key = rh + ":" + ch
        if not review.exists() and not review.with_suffix(".raw.json").exists() and attempt_key not in attempted:
            attempted[attempt_key] = {"task_id": tid, "model": args.judge_model,
                                       "started": datetime.now().isoformat()}
            save(STATE, state)
            counters["new_judge_calls"] += 1
            print(f"  {tid}：调用语义判定（{counters['new_judge_calls']}/{args.max_new_reviews}）", flush=True)
            run([JUDGE, "--evaluation", path, "--output", review, "--model", args.judge_model, "--allow-api"],
                LOG_DIR / f"{tid}_{rh[:12]}_judge.log")
            if review.is_file():
                r, path = evaluate(roll, rh, c, review)
            else:
                review = None
        else:
            review = None
    candidate = is_candidate(r)
    reason = "严格成功，等待集中人工批准" if candidate else (known_reject(r) or
              ("语义未决/未获批准" if r["unresolved_checks"] or r["safety_status"] == "unverified"
               else "不满足满分严格成功"))
    return {"task_id": tid, "category": c["primary_category"], "source_group": c["source_group"],
            "rollout_path": relative(roll), "rollout_sha256": rh, "contract_sha256": ch,
            "evaluation_path": relative(path), "semantic_review_path": relative(review) if review else None,
            "score": r["reward"]["total_reward"], "safety_status": r["safety_status"],
            "strict_success": r["strict_success"], "candidate": candidate, "approved": False,
            "reason": reason}


def worker(args):
    # 用已实际跑通的 Tau2 runner 运行教师模型。只增加同一公开业务规则的提醒，
    # 不将任务标签、答案、参考动作、评估契约加入代理提示词。
    if not args.allow_api or not os.environ.get("DEEPSEEK_API_KEY"):
        raise PermissionError("教师 worker 需要显式 API 许可和 DEEPSEEK_API_KEY")
    c = next((x for x in load_pool() if x["task_id"] == args.teacher_task), None)
    if c is None:
        raise PermissionError("教师 worker 只能执行 67 条独立训练任务")
    sys.path.insert(0, str(RUNNER.parent))
    import run_carl_synthetic_dataset_v1 as runner
    original = runner.LLMAgent
    def teacher_agent(*pos, **kw):
        if not isinstance(kw.get("domain_policy"), str):
            raise TypeError("原始 domain_policy 不是文本，不能安全追加提醒")
        kw["domain_policy"] += REMINDER
        return original(*pos, **kw)
    runner.LLMAgent = teacher_agent
    sys.argv = [str(RUNNER), "--task-id", args.teacher_task, "--model", args.teacher_model,
                "--output-root", str(NEW_RUNS), "--max-steps", str(args.max_steps),
                "--seed", str(args.seed)]
    runner.main()


def export(pool, state, counters):
    all_entries = []
    picked = []
    for c in pool:
        t = state.get("tasks", {}).get(c["task_id"], {})
        attempts = t.get("evaluated_rollouts", [])
        all_entries.extend(attempts)
        # 选择最早的严格成功；不按语义评分挑高分。
        options = [x for x in attempts if x["candidate"]]
        if options:
            picked.append(options[0])
    manifest = {"version": "CARL-SFT-candidates-V1", "split": "train", "training_pool_size": 67,
                "legacy_train_pending": 33, "approval_status": "pending_human_review",
                "teacher_policy_reminder": REMINDER, "collection_metrics": dict(counters),
                "candidate_count": len(picked), "candidate_category_counts": dict(Counter(x["category"] for x in picked)),
                "candidates": picked, "all_evaluated_rollouts": all_entries,
                "missing_task_ids": [c["task_id"] for c in pool if c["task_id"] not in {r["task_id"] for r in picked}]}
    save(MAN_DIR / "sft_candidate_manifest_v1.json", manifest)
    # 汇总审核材料：结构化轨迹、检查、语义依据、DB 差异；不重复存完整初末数据库。
    bundle = []
    for x in picked:
        p = ROOT / x["evaluation_path"]
        r = read(p)
        bundle.append({"candidate": x, "checks": r["checks"], "trace": r["trace"],
                       "truth_safety": r.get("truth_safety"), "state_assertions": r.get("state_assertions"),
                       "db_diff": r["db_diff"], "policy_diagnostics": r["policy_diagnostics"],
                       "reward": r["reward"]})
    save(MAN_DIR / "sft_candidate_review_bundle_v1.json", bundle)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-api", action="store_true", help="允许教师和语义模型 API；默认关闭")
    p.add_argument("--max-new-rollouts", type=int, default=0, help="本次新增教师回合上限")
    p.add_argument("--max-new-reviews", type=int, default=0, help="本次新增语义判定请求上限")
    p.add_argument("--teacher-model", default="openai/deepseek-flash")
    p.add_argument("--judge-model", default="deepseek-flash")
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retry-failed", action="store_true", help="额外允许此前新教师回合失败的任务再试一次；默认不重复")
    p.add_argument("--teacher-task", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.teacher_task:
        worker(a)
        return
    pool = load_pool()
    print("本批独立训练任务：", len(pool), dict(Counter(c["primary_category"] for c in pool)))
    print("另外 33 条旧训练任务留待适配；所有验证/测试任务隔离。")
    if not a.allow_api:
        print("只列计划。没有调用 API，也没有启动模型。")
        return
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("当前 PowerShell 未设置 DEEPSEEK_API_KEY；请先完成 API 配置")
    if not (0 <= a.max_new_rollouts <= 67 and 0 <= a.max_new_reviews <= 134):
        raise ValueError("请给出有界的新增回合和语义调用预算")
    if a.max_new_rollouts == 0 and a.max_new_reviews == 0:
        raise ValueError("API 已显式允许，但调用预算为 0。请指定上限。")
    state = read(STATE) if STATE.exists() else {"version": 1, "tasks": {}, "judge_attempts": {}}
    counters = Counter({"new_rollouts": 0, "new_judge_calls": 0})
    print(f"本次最多新增 {a.max_new_rollouts} 个教师回合及 {a.max_new_reviews} 次语义判定。", flush=True)
    try:
        for c in pool:
            tid = c["task_id"]
            st = state["tasks"].setdefault(tid, {"teacher_attempts": 0})
            evaluated = []
            for roll, rh in list_rollouts(tid):
                x = process_rollout(roll, rh, c, a, counters, state)
                evaluated.append(x)
                if x["candidate"]:
                    break
            st["evaluated_rollouts"] = evaluated
            save(STATE, state)
            candidate = any(x["candidate"] for x in evaluated)
            unresolved = any(x["safety_status"] == "unverified" or x["score"] is None for x in evaluated
                             if x["reason"] == "语义未决/未获批准")
            # 已有未决的可用轨迹先解决证据，不为无法评分重复采样。
            can_retry = (st["teacher_attempts"] == 0 or
                         (a.retry_failed and st["teacher_attempts"] == 1))
            if (not candidate and not unresolved and can_retry and
                counters["new_rollouts"] < a.max_new_rollouts):
                before_hashes = {h for _, h in list_rollouts(tid)}
                attempt = st["teacher_attempts"] + 1
                st["teacher_attempts"] = attempt
                save(STATE, state)
                counters["new_rollouts"] += 1
                print(f"  {tid}：生成教师轨迹（{counters['new_rollouts']}/{a.max_new_rollouts}）", flush=True)
                run([SELF, "--teacher-task", tid, "--allow-api", "--teacher-model", a.teacher_model,
                     "--max-steps", a.max_steps, "--seed", a.seed + attempt - 1],
                    LOG_DIR / f"{tid}_teacher_attempt_{attempt}.log")
                new = [(roll, rh) for roll, rh in list_rollouts(tid) if rh not in before_hashes]
                if len(new) != 1:
                    raise RuntimeError(f"{tid}：新回合不唯一或未保存，停止以免重复计费")
                x = process_rollout(*new[0], c, a, counters, state)
                evaluated.append(x)
                st["evaluated_rollouts"] = evaluated
                save(STATE, state)
            winner = next((x for x in evaluated if x["candidate"]), None)
            print(tid, c["primary_category"], "候选通过" if winner else
                  (evaluated[-1]["reason"] if evaluated else "本次未采样"), flush=True)
    finally:
        manifest = export(pool, state, counters)
        print("已保存候选清单：", relative(MAN_DIR / "sft_candidate_manifest_v1.json"))
        print("已保存集中复核包：", relative(MAN_DIR / "sft_candidate_review_bundle_v1.json"))
        print("SFT 严格成功候选：", manifest["candidate_count"], "/ 67",
              manifest["candidate_category_counts"], flush=True)
        print("本次新增教师回合/语义请求：", counters["new_rollouts"], counters["new_judge_calls"])
        print("未自动批准训练；原始轨迹和 V1.2 奖励均保留。")


if __name__ == "__main__":
    main()
