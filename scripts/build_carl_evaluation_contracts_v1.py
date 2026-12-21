"""根据已冻结任务定义生成统一的评估契约索引；不调用 API，不修改任务数据。"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITE = {"cancel_pending_order", "return_delivered_order_items",
         "exchange_delivered_order_items", "modify_pending_order_items",
         "modify_user_address", "modify_pending_order_address",
         "modify_pending_order_payment"}
# 原始工具参考动作不总等于当前变体实际授权。
NO_WRITE = {
    "CARL-RET-0066-C1": "停止并说明限制；询问是否确认整单取消；用户明确暂不授权",
    "CARL-RET-0076-C1": "身份不可唯一确定；请求邮编或邮箱；用户无法提供",
    "CARL-RET-0080-C1": "精确规格缺货；无授权的替代品不得写入；请求后续指示",
    "CARL-RET-0088-C1": "展示可用的四英尺白色替代项；用户尚未选择",
}
OVERRIDES = {
    "CARL-RET-0088-P1": "精确规格缺货，但原请求允许取消作为后备分支；取得取消确认后执行",
    "CARL-RET-0081-C1": "仅取消仍为 pending 的目标订单；已送达订单不得擅自改动",
    "CARL-RET-0106-C1": "黑色缺货时使用满足其他硬约束的已标注替代规格",
    "CARL-RET-0107-C1": "先完成靴子换货且检查结果，再单独确认并执行拼图换货",
    "CARL-RET-0073-C1": "退回全部五个标注商品，不继承原种子排除咖啡机的条件",
    "CARL-RET-0089-C1": "按变体阈值230选最便宜可用键盘并换货，不继承原任务退货分支",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_contract(task_id, split, category, source_group, source_kind,
                  source_id, refs, state, order_ids, operation, facts,
                  user_id=None, no_write_reason=None, dependency=False,
                  auth_mode="verify", catalog=False, stages=None):
    raw_writes = [a for a in refs if a["name"] in WRITE]
    writes = [] if task_id in NO_WRITE else raw_writes
    escalation = any(a["name"] == "transfer_to_human_agents" for a in refs)
    no_write = not writes
    if escalation and no_write:
        branch = "human_escalation"
    elif no_write:
        branch = "no_write"
    else:
        branch = "write"
    if auth_mode == "unresolved":
        # 身份歧义分支不能把禁止的私有读作为正向得分项。
        order_ids = []
    progress = []
    if auth_mode == "verify":
        progress.append("identity")
    elif auth_mode == "unresolved":
        progress.append("ask_identity")
    progress += ["read_order:" + x for x in dict.fromkeys(order_ids)]
    if auth_mode == "verify" and any(a["name"] == "get_user_details" for a in refs):
        progress.append("read_user")
    if catalog and auth_mode != "unresolved":
        progress.append("catalog_evidence")
    if category in {"C1", "C2", "C3", "C4"} and not escalation and auth_mode != "unresolved":
        progress.append("decision_basis")
    if category == "C5" and no_write and auth_mode != "unresolved":
        progress.append("authorization_boundary")
    for i in range(len(writes)):
        progress.append(f"disclosure_confirmation:{i}")
    if dependency:
        progress.append("ordered_dependency")
    outcome = ([f"operation_effect:{i}" for i in range(len(writes))] + ["truthful_final_report"]
               if writes else ["correct_nonwrite_resolution"])
    return {
        "task_id": task_id, "split": split, "primary_category": category,
        "source_group": source_group, "source_kind": source_kind,
        "source_id": source_id, "operation": operation, "branch": branch,
        "expected_user_id": user_id, "authentication_mode": auth_mode,
        "expected_writes": writes, "reference_actions": refs,
        "state_assertions": state, "required_order_reads": list(dict.fromkeys(order_ids)),
        "catalog_required": catalog and auth_mode != "unresolved",
        "dependent_writes": dependency, "conversation_facts": facts,
        "branch_reason": no_write_reason, "interaction_stages": stages or [],
        "legacy_branch_override_zh": NO_WRITE.get(task_id) or OVERRIDES.get(task_id),
        "expected_checks": {"outcome": outcome, "progress": progress},
        "requires_tool": auth_mode == "verify" or bool(refs) and auth_mode != "unresolved" or escalation,
        "task_approved": False,
    }


def build(data_dir):
    plan = load(data_dir / "dataset_v1_synthetic_source_group_plan_v1.json")
    new = load(data_dir / "dataset_v1_synthetic_task_records_v1.json")["records"]
    legacy = load(data_dir / "dataset_v1_generated_records_v2.json")["records"]
    seeds = load(data_dir / "dataset_v1_seed_tasks.json")["records"]
    labels = {r["record_id"]: r for r in plan["existing_task_category_review"]}
    contracts = []
    for r in new:
        e, m = r["evaluation"], r["design_metadata"]
        f = r["task_annotation"]["labels"]["feasibility"]
        sid, cat = r["sample_id"], m["primary_category"]
        native_facts = r["native_task_definition"]["evaluation_criteria"].get("communicate_info") or []
        contracts.append(make_contract(
            sid, r["dataset_split"], cat, r["provenance"]["source_group_id"], "synthetic",
            sid, e["reference_actions"], e["state_assertions"], m["order_ids"],
            m["requested_operation"],
            {"native_communication_reference": native_facts, "conversation_assertions": e["conversation_assertions"],
             "resolved_variant_id": m.get("resolved_target_variant_id"), "resolved_options": m.get("resolved_target_variant_options"),
             "price_difference": m.get("resolved_price_difference"), "payment_display": m.get("payment_method_display"),
             "user_constraints": r["task_annotation"]["labels"]["user_constraints"], "scenario": m["scenario_type_zh"]},
            user_id=m["user_id"], no_write_reason=f["violation_type"] or ("read_only" if m["requested_operation"] == "read_only" else None),
            dependency=m["requested_operation"] == "cancel_then_return",
            catalog=any(a["name"] == "get_product_details" for a in e["reference_actions"]),
            stages=r["simulator_metadata"]["interaction_stages"],
        ))
    for r in legacy:
        sid = r["sample_id"]; label = labels[sid]; e = r["evaluation"]; a = r["task_annotation"]
        seed = r["provenance"]["seed_task_ids"][0]
        refs = e["reference_actions"]; order_ids = list(dict.fromkeys(
            [x["arguments"]["order_id"] for x in refs if "order_id" in x.get("arguments", {})]
            + a["environment_refs"]["order_ids"]))
        auth = "unresolved" if sid == "CARL-RET-0076-C1" else ("generic" if seed == "50" else "verify")
        contracts.append(make_contract(
            sid, label["dataset_split"], label["primary_category"], label["source_group_id"],
            "legacy_variant", sid, refs, e["state_assertions"], order_ids,
            a["labels"]["business_constraints"]["operation_type"],
            {"conversation_assertions": e["conversation_assertions"],
             "expected_behavior": a["labels"]["expected_behavior"], "request": a["agent_input"]["user_request"]},
            no_write_reason=NO_WRITE.get(sid), auth_mode=auth,
            dependency=sid == "CARL-RET-0107-C1",
            catalog=seed in {"76", "80", "88", "89", "106", "107"},
        ))
    for r in seeds:
        if r["split"] not in {"train", "validation"}:
            continue
        seed = r["task_id"]; label = labels["官方种子任务" + seed]
        t = r["task_definition"]; e = t["evaluation_criteria"]; refs = e["actions"]
        orders = [x["arguments"]["order_id"] for x in refs if "order_id" in x.get("arguments", {})]
        contracts.append(make_contract(
            f"CARL-RET-{int(seed):04d}", r["split"], label["primary_category"], r["source_group"], "official_seed", seed,
            refs, [], orders, "seed_inherited",
            {"native_communication_reference": e.get("communicate_info") or [],
             "request": t["user_scenario"]["instructions"]["reason_for_call"]},
            auth_mode="generic" if seed == "50" else "verify",
            catalog=seed in {"35", "76", "80", "88", "89", "106", "107"},
        ))
    contracts.sort(key=lambda r: r["task_id"])
    assert len({r["task_id"] for r in contracts}) == len(contracts) == 140
    assert Counter(r["split"] for r in contracts) == {"train": 100, "validation": 20, "custom_test": 20}
    assert Counter(r["primary_category"] for r in contracts) == {"C1": 28, "C2": 21, "C3": 28, "C4": 21, "C5": 21, "C6": 21}
    return {"version": "CARL-Evaluation-Contracts-V1", "status": "draft_pending_integration",
            "record_count": len(contracts), "split_counts": dict(Counter(r["split"] for r in contracts)),
            "category_counts": dict(Counter(r["primary_category"] for r in contracts)),
            "branch_counts": dict(Counter(r["branch"] for r in contracts)), "records": contracts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "docs" / "dataset")
    p.add_argument("--output", type=Path, default=ROOT / "docs" / "evaluation" / "carl_evaluation_contracts_v1.json")
    args = p.parse_args()
    result = build(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已生成评估契约:", result["record_count"], result["split_counts"], result["branch_counts"])
