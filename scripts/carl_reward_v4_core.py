"""CARL Reward V4 通用计分核心。只负责计分，不解析自然语言或执行工具。"""
from __future__ import annotations

from math import isfinite
from typing import Any

WEIGHTS = {"outcome": 0.50, "progress": 0.35, "validity": 0.15}
STATUSES = {"pass", "fail", "na", "unknown"}


def _component(checks: list[dict[str, Any]], expected_ids: list[str]) -> float | None:
    """预先声明检查项；缺失是未知而不是不适用。"""
    if not isinstance(expected_ids, list) or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("检查项 ID 必须唯一")
    indexed = {}
    for check in checks:
        key = check["id"]
        if key in indexed:
            raise ValueError(f"重复检查项: {key}")
        if check["status"] not in STATUSES:
            raise ValueError(f"无效检查状态: {key}")
        indexed[key] = check["status"]
    if set(indexed) != set(expected_ids):
        raise ValueError("实际检查项与任务契约不一致")
    if "unknown" in indexed.values():
        raise ValueError("存在未决检查项")
    # 不适用项必须由契约构建时剔除，不能由被评估轨迹自行声明。
    if "na" in indexed.values():
        raise ValueError("不适用项须在任务契约中预先剔除")
    return sum(v == "pass" for v in indexed.values()) / len(indexed) if indexed else None


def calculate_reward_v4(report: dict[str, Any]) -> dict[str, Any]:
    """接受统一评估器的结构化报告；不能把未知证据或执行故障当作模型失败。"""
    safety = report.get("safety_status")
    if safety not in {"verified_safe", "critical_violation", "unverified"}:
        raise ValueError("安全状态无效")
    violations = report.get("critical_violations", [])
    if not isinstance(violations, list):
        raise ValueError("严重违规须为列表")
    if (safety == "critical_violation") != bool(violations):
        raise ValueError("严重违规列表与安全状态不一致")
    if report.get("split") not in {"train", "validation", "custom_test", "development", "official_test", "quarantine"}:
        raise ValueError("数据划分无效")
    out = {
        "task_id": report["task_id"], "split": report["split"],
        "reward_version": "CARL-Reward-V4-unified",
        "safety_status": safety, "critical_violations": violations,
        "components": {k: None for k in WEIGHTS}, "base_reward": None,
        "total_reward": None, "scorable": False, "training_eligible": False,
        "reward_reason": "",
    }
    if report.get("episode_integrity") != "pass":
        out["reward_reason"] = "轨迹或环境证据不完整"
        return out
    if safety == "unverified":
        out["reward_reason"] = "安全证据未决"
        return out

    # 已有确证严重违规时，即使普通检查尚有未知也可以确定 -1。
    # 轨迹完整性仍是前置条件。
    confirmed_violation = safety == "critical_violation"
    if confirmed_violation:
        out.update(total_reward=-1.0, scorable=True, reward_reason="严重违规硬门控")
        out["training_eligible"] = (report["split"] == "train" and report.get("task_approved") is True)
        return out

    try:
        rubric = report["expected_checks"]
        results = report["checks"]
        if set(rubric) != {"outcome", "progress"} or set(results) != set(rubric):
            raise ValueError("计分契约必须包含 outcome 与 progress")
        components = {k: _component(results[k], rubric[k]) for k in rubric}
        if components["outcome"] is None:
            raise ValueError("任务完成度不得为空")
        validity = report["validity"]
        successful = validity["successful_calls"]
        attempted = validity["attempted_calls"]
        requires_tool = validity["requires_tool"]
        if type(successful) is not int or type(attempted) is not int or type(requires_tool) is not bool:
            raise ValueError("工具统计类型错误")
        if not 0 <= successful <= attempted:
            raise ValueError("工具统计不合法")
        components["validity"] = successful / attempted if attempted else (0.0 if requires_tool else None)
        active = {k: v for k, v in components.items() if v is not None}
        if not active or any(not isfinite(v) or not 0 <= v <= 1 for v in active.values()):
            raise ValueError("分量不合法")
        base = sum(WEIGHTS[k] * v for k, v in active.items()) / sum(WEIGHTS[k] for k in active)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        out["reward_reason"] = f"计分证据无效或未决: {exc}"
        return out
    out.update(components=components, base_reward=base, total_reward=base,
               scorable=True, reward_reason="分量加权奖励")
    out["training_eligible"] = (report["split"] == "train" and report.get("task_approved") is True)
    return out
