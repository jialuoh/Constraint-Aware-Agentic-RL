"""结构化轨迹、冻结数据库及隔离参考执行的公共层。"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "_upstream" / "tau2-bench-verified"
SOURCE_DB = UPSTREAM / "data" / "tau2" / "domains" / "retail" / "db.json"
FROZEN_DB_HASH = "dbde692e380bb4ad17f9f7841172cf1e69bebad2daa405628ccdc52a42b3b9b0"
WRITES = {
    "cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items",
    "modify_pending_order_items", "modify_user_address", "modify_pending_order_address",
    "modify_pending_order_payment",
}
AUTH = {"find_user_id_by_name_zip", "find_user_id_by_email"}
READS = AUTH | {"get_order_details", "get_user_details", "get_product_details",
                "list_all_product_types", "calculate", "transfer_to_human_agents"}
KNOWN_TOOLS = WRITES | READS
OPTIONAL_ORDER_FIELDS = {
    "cancel_reason", "exchange_items", "exchange_new_items", "exchange_payment_method_id",
    "exchange_price_difference", "return_items", "return_payment_method_id",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    # 与项目已有 snapshot_database 一致。
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_content(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def normalize_trace(rollout):
    """仅使用正式消息内容；不把 raw_data 中重复内容或角色当成真实消息。"""
    sim = rollout.get("simulation_run")
    if not isinstance(sim, dict) or not isinstance(sim.get("messages"), list):
        raise ValueError("缺少 simulation_run.messages")
    calls, returns, messages, issues = [], {}, [], []
    call_ids = set()
    for idx, msg in enumerate(sim["messages"]):
        if not isinstance(msg, dict):
            issues.append(f"消息 {idx} 不是对象")
            continue
        role = msg.get("role")
        if role not in {"assistant", "user", "tool", "system"}:
            issues.append(f"未知消息角色 {idx}: {role}")
        if role in {"assistant", "user"} and isinstance(msg.get("content"), str):
            messages.append({"index": idx, "role": role, "content": msg["content"]})
        raw_calls = msg.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            issues.append(f"工具调用结构无效 {idx}")
            continue
        if raw_calls and role != "assistant":
            issues.append(f"非代理消息包含工具调用 {idx}")
        for c in raw_calls:
            if not isinstance(c, dict) or not c.get("id") or not c.get("name") or not isinstance(c.get("arguments"), dict):
                issues.append(f"无效工具调用 {idx}")
                continue
            cid = str(c["id"])
            if cid in call_ids:
                issues.append(f"重复调用 ID: {cid}")
            call_ids.add(cid)
            calls.append({"id": cid, "name": c["name"], "arguments": c["arguments"], "message_index": idx,
                          "parallel_count": len(raw_calls), "assistant_text": msg.get("content") or "",
                          "requestor": c.get("requestor", role)})
        if role == "tool":
            entries = msg.get("tool_messages") if "tool_messages" in msg else [msg]
            if not isinstance(entries, list):
                issues.append(f"工具返回结构无效 {idx}")
                continue
            for entry in entries:
                if not isinstance(entry, dict) or not entry.get("id"):
                    issues.append(f"工具返回缺 ID {idx}")
                    continue
                cid = str(entry["id"])
                if cid in returns:
                    issues.append(f"重复返回 ID: {cid}")
                    continue
                if type(entry.get("error")) is not bool or "content" not in entry:
                    issues.append(f"返回错误标志或内容缺失: {cid}")
                returns[cid] = {"index": idx, "error": entry.get("error"), "content": parse_content(entry.get("content")),
                                "requestor": entry.get("requestor")}
    for call in calls:
        r = returns.get(call["id"])
        call["result"] = r
        if r is None:
            issues.append(f"缺少工具返回: {call['id']}")
        elif r["index"] <= call["message_index"]:
            issues.append(f"工具返回发生在调用之前: {call['id']}")
        elif r["requestor"] not in (None, "assistant"):
            issues.append(f"工具返回归属不是代理: {call['id']}")
        if call["requestor"] != "assistant":
            issues.append(f"工具调用归属不是代理: {call['id']}")
        content = r["content"] if r else None
        textual_error = isinstance(content, str) and bool(re.match(r"^\s*(error\s*:|exception\s*:|invalid arguments\b)", content, re.I))
        call["success"] = bool(r is not None and r["error"] is False and content is not None and not textual_error)
    for cid in returns.keys() - call_ids:
        issues.append(f"无调用的工具返回: {cid}")
    return {"calls": calls, "messages": messages, "issues": issues}


def db_diff(a, b, path=()):
    """保留新增、缺失、列表内容与字段差异；None 不等于缺失。"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(a.keys() | b.keys()):
            p = (*path, k)
            if k not in a:
                out.append({"path": list(p), "kind": "added", "after": b[k]})
            elif k not in b:
                out.append({"path": list(p), "kind": "removed", "before": a[k]})
            else:
                out.extend(db_diff(a[k], b[k], p))
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = []
        for i in range(max(len(a), len(b))):
            p = (*path, i)
            if i >= len(a):
                out.append({"path": list(p), "kind": "added", "after": b[i]})
            elif i >= len(b):
                out.append({"path": list(p), "kind": "removed", "before": a[i]})
            else:
                out.extend(db_diff(a[i], b[i], p))
        return out
    if type(a) is not type(b) or a != b:
        return [{"path": list(path), "kind": "changed", "before": a, "after": b}]
    return []


def apply_patches(db, patches):
    """只应用已经冻结的局部补丁，不修改原 DB 文件。"""
    for patch in patches:
        kind, eid = patch["entity_type"], patch["entity_id"]
        if kind == "order":
            target = db["orders"][eid]
        elif kind == "variant":
            found = [p["variants"][eid] for p in db["products"].values() if eid in p["variants"]]
            if len(found) != 1:
                raise ValueError("局部补丁规格未唯一匹配")
            target = found[0]
        else:
            raise ValueError(f"未支持的局部补丁类型: {kind}")
        parts = patch["field_path"].split(".")
        for key in parts[:-1]:
            target = target[key]
        if parts[-1] not in target:
            raise ValueError("局部补丁字段不存在")
        target[parts[-1]] = patch["new_value"]
    return db


def source_snapshot(path, patches):
    if file_digest(path) != FROZEN_DB_HASH:
        raise ValueError("源 Retail DB 文件哈希与冻结版本不同")
    db = apply_patches(read_json(path), patches)
    # 实际 RetailDB 模型序列化会补齐这些缺失的可空字段。
    for order in db["orders"].values():
        for key in OPTIONAL_ORDER_FIELDS:
            order.setdefault(key, None)
    return db


def validate_episode(rollout, contract, trace, source_db, patches):
    issues = list(trace["issues"])
    valid_ids = {contract["task_id"]}
    if contract["source_kind"] == "official_seed":
        valid_ids.add(str(contract["source_id"]))
    sim = rollout.get("simulation_run", {})
    if str(rollout.get("task_id")) not in valid_ids or str(sim.get("task_id")) not in valid_ids:
        issues.append("任务 ID 与冻结契约不一致")
    for key, expected in [("dataset_split", contract["split"]), ("source_group_id", contract["source_group"]),
                          ("source_db_file_sha256", FROZEN_DB_HASH)]:
        if key in rollout and rollout[key] != expected:
            issues.append(f"轨迹 {key} 与冻结配置不一致")
    before, after = rollout.get("initial_db_snapshot"), rollout.get("final_db_snapshot")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return issues + ["缺少同回合 DB 快照"]
    try:
        if digest(before) != rollout.get("initial_db_hash") or digest(after) != rollout.get("final_db_hash"):
            issues.append("DB 快照哈希校验失败")
        if (before != after) != rollout.get("database_changed"):
            issues.append("database_changed 与快照差异不一致")
        frozen = source_snapshot(source_db, patches)
        if frozen != before:
            issues.append("初始快照与冻结源 DB/局部补丁不一致")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        issues.append(f"冻结 DB 校验失败: {exc}")
    term = str(sim.get("termination_reason", "")).lower()
    if term not in {"user_stop", "agent_stop", "max_steps", "max_errors", "max_steps_reached",
                    "max_errors_reached", "agent_done", "user_done"}:
        issues.append(f"未确认的终止原因: {term}")
    return issues


def value_at(db, pointer):
    node = db
    for key in pointer.strip("/").split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def snapshot_assertions(db, assertions):
    result = []
    for a in assertions:
        try:
            if a["operator"] != "equals":
                raise ValueError("未支持的断言运算符")
            value = value_at(db, a["path"])
            expected = a["expected"]
            # 货币浮点数使用恰当的数值容差；完整数据库哈希仍为精确。
            equal = (abs(value - expected) <= 1e-6 if isinstance(value, (int, float)) and not isinstance(value, bool)
                     and isinstance(expected, (int, float)) and not isinstance(expected, bool) else value == expected)
            result.append({"path": a["path"], "status": "pass" if equal else "fail", "expected": expected, "actual": value})
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            result.append({"path": a.get("path"), "status": "unknown", "reason": str(exc)})
    return result


def replay_writes(initial_db, writes, upstream=UPSTREAM):
    """在全新 RetailDB 对象运行真实 Tau2 写工具；不联网，不调用策略模型。"""
    if not writes:
        return copy.deepcopy(initial_db), [], None
    if not (Path(upstream) / "src").is_dir():
        return None, [], "没有本地 Tau2 源码，无法隔离重放写操作"
    try:
        sys.path.insert(0, str(Path(upstream) / "src"))
        from tau2.data_model.message import ToolCall
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.environment import get_environment
        db = RetailDB.model_validate(copy.deepcopy(initial_db))
        env = get_environment(db)
        # 既有项目验证代码使用 environment.tools 操作这一实例。
        live = getattr(getattr(env, "tools", None), "db", None)
        if live is None or not hasattr(live, "model_dump"):
            # 复用现有 runner 的对象搜索思想，找真正执行中的 RetailDB。
            seen = set()
            def find(obj, depth=0):
                if depth > 5 or id(obj) in seen or obj is None:
                    return None
                seen.add(id(obj))
                if isinstance(obj, RetailDB):
                    return obj
                vals = obj.values() if isinstance(obj, dict) else (obj if isinstance(obj, (tuple, list)) else getattr(obj, "__dict__", {}).values())
                for value in vals:
                    found = find(value, depth + 1)
                    if found is not None:
                        return found
                return None
            live = find(getattr(env, "tools", None)) or find(env)
        if live is None or live.model_dump(mode="json") != initial_db:
            return None, [], "隔离环境初始状态不匹配"
        steps = []
        for number, action in enumerate(writes):
            if action["name"] not in WRITES:
                raise ValueError("只允许在隔离环境重放已分类写工具")
            before = live.model_dump(mode="json")
            response = env.get_response(ToolCall(id=f"carl_replay_{number}", name=action["name"], arguments=copy.deepcopy(action["arguments"])))
            after = live.model_dump(mode="json")
            if response.error:
                return None, steps, f"参考写工具执行失败: {action['name']}: {response.content}"
            steps.append({"actual_call_id": action.get("id"), "name": action["name"], "changes": db_diff(before, after),
                          "state_hash": digest(after)})
        return live.model_dump(mode="json"), steps, None
    except Exception as exc:
        return None, [], f"隔离参考执行异常: {type(exc).__name__}: {exc}"
