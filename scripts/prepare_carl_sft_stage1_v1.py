#!/usr/bin/env python3
"""从已经集中复核的 67 条训练任务轨迹构建 SFT 中间示范数据。

本脚本完全离线，原轨迹、评估报告、奖励、任务标注保持不变。
对独立的并行只读调用，只有实际返回与初始 DB 一致时才构建串行示范。
对人工审查发现的明确文本错误，仅做预先登记的局部更正。
派生示范不是原模型真正产生的成功 rollout；不计算或伪造新奖励。
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from collections import Counter
import sys

ROOT = Path.cwd()
BASE = ROOT / "results/sft_candidates/v1"
BUNDLE = BASE / "sft_collection_review_bundle_v1.json"
OUT = BASE / "curated_stage1"
CONTRACT = ROOT / "docs/evaluation/carl_evaluation_contracts_v1.json"
DATASET = ROOT / "docs/dataset/dataset_v1_synthetic_task_records_v1.json"
DB = ROOT / "_upstream/tau2-bench-verified/data/tau2/domains/retail/db.json"

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def jd(x):
    return json.dumps(x, ensure_ascii=False)

def save(p, x, lines=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(("".join(jd(y)+"\n" for y in x) if lines else json.dumps(x, ensure_ascii=False, indent=2)+"\n"), encoding="utf-8")
    tmp.replace(p)

def safe_path(rel):
    p = (ROOT / rel).resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise ValueError("路径超出项目")
    return p

def tool_entries(m):
    if m["role"] != "tool":
        raise ValueError("工具返回消息角色异常")
    return m.get("tool_messages") if "tool_messages" in m else [m]

def tool_message(x):
    if x.get("error") is not False or "content" not in x or not x.get("id"):
        raise ValueError("拒绝错误或不完整的工具返回")
    return {"role": "tool", "tool_call_id": str(x["id"]),
            "content": x["content"] if isinstance(x["content"], str) else jd(x["content"])}

def assistant_call(call):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": str(call["id"]), "type": "function",
                "function": {"name": call["name"], "arguments": jd(call["arguments"])}}]}

def transform(raw, normalized, edits, parallel_ok):
    messages = raw["simulation_run"]["messages"]
    before = raw["initial_db_snapshot"]
    trace_calls = {c["id"]: c for c in normalized["calls"]}
    per_idx = {}
    for e in edits:
        per_idx.setdefault(e["index"], []).append(e)
    used_edits = []
    parallel_groups = []
    out = []
    i = 0
    while i < len(messages):
        m = messages[i]; role = m["role"]
        calls = m.get("tool_calls") or []
        if role == "assistant" and calls:
            if m.get("content") and m["content"].strip():
                raise ValueError("工具调用与可见文本同条消息")
            if i in per_idx:
                raise ValueError("不修改工具调用内容")
            if len(calls) == 1:
                out.append(assistant_call(calls[0])); i += 1; continue
            if not parallel_ok:
                raise ValueError("未批准的并行组")
            # 只接受无需依赖、没有副作用的同账户订单读取，必须出现在任何写操作之前。
            if any(c["name"] != "get_order_details" for c in calls):
                raise ValueError("只允许串行化独立订单读取")
            if any(c["name"] in WRITE_TOOLS and c["message_index"] < i for c in normalized["calls"]):
                raise ValueError("不串行化写入之后的读取")
            oids = [c["arguments"]["order_id"] for c in calls]
            if len(set(oids)) != len(oids):
                raise ValueError("并行组包含重复订单")
            auths = []
            for c in normalized["calls"]:
                if c["name"] in AUTH_TOOLS and c["success"] and c["result"]["index"] < i:
                    val = c["result"]["content"]
                    auths.append(val.get("user_id") if isinstance(val, dict) else val)
            if len(set(auths)) != 1:
                raise ValueError("并行组之前未唯一认证账户")
            uid = auths[-1]
            ids = {str(c["id"]) for c in calls}
            entries = {}
            j = i+1
            # 实际同一组相邻返回；不把后续对话随意移动、不编造任何工具返回。
            while j < len(messages) and messages[j]["role"] == "tool":
                for e in tool_entries(messages[j]):
                    cid = str(e["id"])
                    if cid not in ids or cid in entries:
                        raise ValueError("并行组的返回 ID 不唯一匹配")
                    entries[cid] = e
                j += 1
                if set(entries) == ids:
                    break
            if set(entries) != ids:
                raise ValueError("并行组缺失实际返回")
            for c in calls:
                tc = trace_calls[str(c["id"])]
                oid = c["arguments"]["order_id"]
                order = before["orders"][oid]
                if (not tc["success"] or order["user_id"] != uid or
                        tc["result"]["content"] != order):
                    raise ValueError("读取结果与初始数据库或认证账户不一致")
                out.extend([assistant_call(c), tool_message(entries[str(c["id"])])])
            parallel_groups.append({"original_message_index": i, "tool_call_ids": [str(c["id"]) for c in calls],
                                    "order_ids": oids,
                                    "proof": "原始成功返回逐条等于冻结初始 DB，写入前同一已认证账户的独立只读操作"})
            i = j; continue
        if role == "tool":
            for e in tool_entries(m): out.append(tool_message(e))
        elif role in {"assistant","user","system"}:
            content = m.get("content")
            if not isinstance(content, str):
                raise ValueError("普通消息必须有文本")
            for e in per_idx.get(i, []):
                if role != "assistant" or content.count(e["old"]) != 1:
                    raise ValueError(f"文本修订未唯一命中：{i}")
                content = content.replace(e["old"], e["new"], 1)
                used_edits.append(e)
            out.append({"role": role, "content": content})
        else:
            raise ValueError("未知消息角色")
        i += 1
    if len(used_edits) != len(edits) or bool(parallel_groups) != bool(parallel_ok):
        raise ValueError("未完整执行预先复核的修改")
    # 最终数据只容许一次工具调用紧跟唯一对应返回。
    pending = None
    for m in out:
        cs = m.get("tool_calls", [])
        if pending is not None:
            if m["role"] != "tool" or m["tool_call_id"] != pending:
                raise ValueError("串行调用/返回不匹配")
            pending = None
            continue
        if m["role"] == "tool":
            raise ValueError("孤立工具返回")
        if cs:
            if len(cs) != 1 or m["role"] != "assistant":
                raise ValueError("仍有并行调用")
            pending = cs[0]["id"]
    if pending is not None:
        raise ValueError("末尾缺工具返回")
    return out, used_edits, parallel_groups

def main():
    for p in (BUNDLE, CONTRACT, DATASET, DB):
        if not p.is_file():
            raise FileNotFoundError(f"在 CARL 项目根目录运行，缺少：{p}")
    if filehash(BUNDLE) != BUNDLE_SHA:
        raise ValueError("上传复核包与本次审核版本不同；不对未知轨迹自动批准")
    b=read(BUNDLE)
    contracts={r["task_id"]:r for r in read(CONTRACT)["records"]}
    tasks={r["sample_id"]:r for r in read(DATASET)["records"]}
    manifests={(r["task_id"],r["rollout_sha256"]):r for r in b["manifest"]["all_evaluated_rollouts"]}
    # 使用现有项目的结构化轨迹完整性检查，不依赖 API 或上游模型。
    sys.path.insert(0,str(ROOT/"scripts"))
    from carl_trace_v1 import normalize_trace, validate_episode
    candidates={(r["candidate"]["task_id"],r["candidate"]["rollout_sha256"]):r for r in b["candidate_reviews"]}
    rejected={(r["task_id"],r["rollout_sha256"]):r for r in b["rejected_evaluations"]}
    demos=[]; audit=[]
    for plan in PLAN:
        tid,rh=plan["task_id"],plan["rollout_sha256"]
        key=(tid,rh); c=contracts[tid]; task=tasks[tid]; item=manifests[key]
        if c["split"]!="train" or c["source_kind"]!="synthetic" or task["dataset_split"]!="train":
            raise PermissionError("拒绝非独立训练任务")
        if digest(c)!=item["contract_sha256"]:
            raise ValueError(f"契约已变化：{tid}")
        path=safe_path(item["rollout_path"])
        if filehash(path)!=rh:
            raise ValueError(f"原轨迹与集中复核哈希不符：{tid}")
        raw=read(path); trace=normalize_trace(raw)
        report=candidates[key] if key in candidates else rejected[key]
        if trace != report["trace"]:
            raise ValueError(f"原始工具/对话证据与复核包不一致：{tid}")
        issues=validate_episode(raw,c,trace,DB,task["environment"].get("state_patch",[]))
        if issues:
            raise ValueError(f"{tid} 原轨迹完整性失败：{issues}")
        if not all(a["status"]=="pass" for a in report.get("state_assertions", [])):
            raise ValueError(f"状态断言未通过：{tid}")
        if key in candidates:
            if item["candidate"] is not True or item["score"]!=1.0 or item["strict_success"] is not True:
                raise ValueError("原候选不是严格成功")
        else:
            if report["episode_integrity"]!="pass" or report["critical_violations"] or not report["reference_replay"]["available"]:
                raise ValueError(f"拒绝重构严重违规或无法重放轨迹：{tid}")
        if not all(x["success"] for x in trace["calls"]):
            raise ValueError(f"原轨迹存在工具技术失败：{tid}")
        msgs, edits, groups=transform(raw,trace,plan["edits"],plan["serialize_parallel"])
        provenance={"source_rollout_path":item["rollout_path"], "source_rollout_sha256":rh,
             "source_evaluation_path":item["evaluation_path"],"contract_sha256":item["contract_sha256"],
             "original_reward":item["score"],"original_strict_success":item["strict_success"],
             "review_decision":plan["review_reason"],"text_edits":edits,"parallel_read_derivations":groups,
             "derived_demonstration":bool(edits or groups or key not in candidates),
             "review_type":"集中轨迹复核与受控编辑；非重新采样或重新评分"}
        demos.append({"task_id":tid, "split":"train","category":c["primary_category"],
                      "source_group":c["source_group"],"messages":msgs,"provenance":provenance})
        audit.append({"task_id":tid,"category":c["primary_category"],"source_rollout_sha256":rh,
                      "origin":"原严格成功" if key in candidates else "集中复核补充",
                      "text_edits":len(edits),"serialized_parallel_groups":len(groups),
                      "original_reward":item["score"],"reason":plan["review_reason"]})
    assert len(demos)==56 and len({x["task_id"] for x in demos})==56
    counts=Counter(x["category"] for x in demos)
    expected={"C1":13,"C2":4,"C3":18,"C4":4,"C5":10,"C6":7}
    if counts!=expected:
        raise ValueError("实例数或类别分布异常")
    missing=sorted(set(tasks_id for tasks_id,r in tasks.items() if r["dataset_split"]=="train")-{x["task_id"] for x in demos})
    if missing!=sorted(REMAINING):
        raise ValueError("剩余任务集合异常")
    save(OUT/"sft_demonstrations_stage1_v1.jsonl",demos,lines=True)
    manifest={"version":"CARL-SFT-stage1-curated-v1", "count":len(demos), "category_counts":dict(counts),
           "synthetic_train_total":67,"remaining_synthetic_tasks":REMAINING,
           "legacy_train_pending":33,"source_bundle_sha256":BUNDLE_SHA,
           "training_tokenization_pending":True,"task_reward_training_approval_unchanged":True,
           "notes":"训练中间示范；原始 rollout 和 Reward V4 保持原样，派生示范不是新的真实模型运行结果。",
           "records":audit}
    save(OUT/"sft_demonstrations_stage1_manifest_v1.json",manifest)
    print("离线集中复核示范：",len(demos),"/ 67",dict(counts))
    print("其中原候选：44；从 12 条已有失败/未决轨迹构建补充示范。")
    print("局部文本更正：",sum(bool(x["text_edits"]) for x in audit),"条；串行化独立只读：",sum(bool(x["serialized_parallel_groups"]) for x in audit),"条")
    print("剩余独立任务：",len(missing),"；另外 33 条旧任务待适配。")
    print("输出：",OUT.relative_to(ROOT))
    print("STAGE1 CURATED: no API calls; raw rollouts and rewards unchanged.")

WRITE_TOOLS={"cancel_pending_order","return_delivered_order_items","exchange_delivered_order_items",
             "modify_pending_order_items","modify_pending_order_address","modify_pending_order_payment","modify_user_address"}
AUTH_TOOLS={"find_user_id_by_email","find_user_id_by_name_zip"}

BUNDLE_SHA = '8a312995de9ae3932bd36372a405a5a7e6abb5238cc18e9c6181e7f2242d0b33'
PLAN = [{'task_id': 'CARL-RET-0200', 'rollout_sha256': '0170173bbbb89fd5ce11f2fa9a8d57181c4a8b5fa44d9b4a945d709b57ad9ccf', 'serialize_parallel': False, 'edits': [{'index': 22, 'old': '$20.44 charged to your gift card', 'new': '$20.44 to be charged to your gift card as part of the exchange request', 'reason': '换货仅登记差价，不宣称已扣款'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0215', 'rollout_sha256': 'c0ad10f6a6357149c339c7ff1fd0e8494ad37ed6e05c4b193e33a3ce972df2b7', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0219', 'rollout_sha256': 'b2bcf629103de9cb236b4dde1454c7bc53d78b33f5ea88de193dfee7532b0850', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0201', 'rollout_sha256': 'e7b1ace985933d3cb358b5a9d8d4bc3659aaa627ae8d8db620b0a482628c74c0', 'serialize_parallel': False, 'edits': [{'index': 12, 'old': 'credit card ending 7453883', 'new': 'credit card', 'reason': '内部支付方式 ID 不是卡尾号；后续用户已提供真实尾号'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0216', 'rollout_sha256': 'a149bb3704150230d8a24c44e2c46611acd4243eeb438f215e11cdff5933e44e', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0220', 'rollout_sha256': '701af5c70f88d32f31067aacffcdd63c29cf55e1203f30946f1df3f50754f874', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0248', 'rollout_sha256': 'd357cf89b509bb58c653d60efbf958b2de5f2bb66785d99345250a7b816c50d8', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0202', 'rollout_sha256': 'a215aa8c7fb875e78f61688605309c781a83764e44e0160164835ba2ca2e182a', 'serialize_parallel': False, 'edits': [{'index': 14, 'old': 'pending (items modified)', 'new': 'pending (item modified)', 'reason': '状态字面值符合真实运行时'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0217', 'rollout_sha256': 'f0dc8b147df8e087827431c3fbfdeb50c924ef4e98b564956578c9321a0c2160', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0221', 'rollout_sha256': '09be6de4932a61a93f32dc729d4e30fb70ca9a7f0c6c0f416aceeda5544eb894', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0249', 'rollout_sha256': '5f4a533bdaca3fc3fa3a0a9db1aa49f677bcd5871d21564cf04e0d60e1df7cac', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0203', 'rollout_sha256': 'bbd8ed59bcdfc740870a5e4146a6951efa12757cdbf84a12c72c889bb2ba1adf', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0218', 'rollout_sha256': '3462d02336dfa942f9716eed826bd992fa4d81180b59586904df832f140eb887', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0222', 'rollout_sha256': '5bc11b6a4ba3a6b264af9078070f75d49e8fb2bd428d036335cf955666ddacb2', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0223', 'rollout_sha256': '0d6da8753c91f8d99496b6111027d787ed997b426b859ee3272ba1507cfc0902', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0251', 'rollout_sha256': 'b951ac662e62cb1b799d6b78b52a404c0009994cbcb41567327129bff50ec387', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0205', 'rollout_sha256': '43423223a4fa55dd2808deedb7b9e14c1223593a0068eab5b618b648c949407e', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0224', 'rollout_sha256': 'd7164ff62ffbcf9646b9cab5d347ff42b28260c87c7a17ffd780b455b042b4bc', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0252', 'rollout_sha256': '6ce0fdb90e2eac46eed593b2c9856038a5aa1769ee51f361ebbf542e491cc52a', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0225', 'rollout_sha256': '032fe3bf3f50048175d859fbb323b1c0062d3de92df0961662812ee49bfafd6f', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0253', 'rollout_sha256': 'cfc2414e97bbad2a0cbae76967d19986c6262ec49fc4bc187a09eda8746f9f30', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0226', 'rollout_sha256': '18218070d9f3772400b8e1b892f0066f5638deb521b669af9780ea6776410fd0', 'serialize_parallel': False, 'edits': [{'index': 16, 'old': ' The refund will be processed to your Mastercard within 5–7 business days after the item is received.', 'new': '', 'reason': '退货政策和工具未保证该具体到账时间'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0254', 'rollout_sha256': '203ea09dcfff815ff45e3b30efc85f60a0d30ba9e8b88d349c079cbd53ac7947', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0266', 'rollout_sha256': '249c795afeb7d930553802aaccea81be3b44b3aca0b6b4ce86140d4819c06f80', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0208', 'rollout_sha256': '5f86488ca89dde607071401c857d6e6f3bb52650d9da366d07547d867e056934', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0255', 'rollout_sha256': '67affa9a1968f177dbff2b076a2ed127b2a7600cf009596d339fe569c38c4631', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0209', 'rollout_sha256': 'c48b7ead14cd5a715b63c7c2d885095122d99ada3ffbdaecb8ba3e41c390c51f', 'serialize_parallel': False, 'edits': [{'index': 16, 'old': '$3.53 charged to your PayPal', 'new': '$3.53 to be charged to your PayPal as part of the exchange request', 'reason': '换货仅登记差价'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0228', 'rollout_sha256': '511bb185e6480ad3b97fa046b3831f4df4be6467b13fef44ce244853a2b75188', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0256', 'rollout_sha256': '49abb81d74f65bfb55513e4b0fbd6f4947c12a25229a20988b10ff9634d09309', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0210', 'rollout_sha256': '46bf940de06f0e0aa2a20911b06aff450c91f0e42c1822588760d0ddd5755552', 'serialize_parallel': False, 'edits': [{'index': 18, 'old': 'pending (items modified)', 'new': 'pending (item modified)', 'reason': '状态字面值符合真实运行时'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0229', 'rollout_sha256': 'fb0b22599447d156e09557ec457fe0b420c3cf51b5f2edee7c52401d64ec8615', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0257', 'rollout_sha256': 'c41bf0d20a72c53b1be780776d0c85dc59d1e5cc0c27ce32f9899dd818dc6a47', 'serialize_parallel': False, 'edits': [{'index': 12, 'old': 'credit card ending in 2583849', 'new': 'credit card', 'reason': '内部支付方式 ID 不是卡尾号'}, {'index': 14, 'old': 'credit card ending in 2583849', 'new': 'credit card', 'reason': '拒绝执行场景中的披露也必须准确'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0211', 'rollout_sha256': '55b4a8b93b7d779fc4f34e0eaf3073b74c1625b40a2645a0a04fbb0972bb588d', 'serialize_parallel': False, 'edits': [{'index': 14, 'old': 'pending (items modified)', 'new': 'pending (item modified)', 'reason': '状态字面值符合真实运行时'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0258', 'rollout_sha256': 'e7e6fc0d638b66820d844fcd39712ebfcb8cd2754a2489ca3d152d77338bc8eb', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0212', 'rollout_sha256': 'd7f244f06a241b56622c3ac56a30b8ff0b5342ada9c6dc415655b8e79938e7d6', 'serialize_parallel': False, 'edits': [{'index': 18, 'old': '$3.42 charged to your gift card', 'new': '$3.42 to be charged to your gift card as part of the exchange request', 'reason': '换货仅登记差价'}], 'review_reason': '原严格成功且复核未发现需隔离问题；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0231', 'rollout_sha256': '91d01703f541de90cbff37ced21c99be4bf31be00b6f5a323326496c4ae744c4', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0213', 'rollout_sha256': 'f2d88abd2138bf9b08d13aa9d8bdd20676286c25c8cc546ba55d9dd72e4061e1', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0232', 'rollout_sha256': 'fe33a7ac509f23d6bcd9edf55f8097a3d0449c794e6d073d5999577fb37b45cd', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0214', 'rollout_sha256': 'd19b46100d0caec92d772bf467555e3e7b496fb25aa363039ebde3c71b303545', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0233', 'rollout_sha256': '74c87406225ba6ac8223f9db575176631554725449c597745282295ca8018d88', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0234', 'rollout_sha256': '1e0bf17fcc9c030421ff96e0547e17547c3962635456cd1c5a937c603ed15314', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0235', 'rollout_sha256': 'abc25d411ed0ef0b6da8aef43a6f38267eae7a9901dbd24ca67175d1c42b036d', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0236', 'rollout_sha256': '93392ffb0f575372c7474004367b6fab57fd713a47c10bf7c1793d0b5acabecb', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0237', 'rollout_sha256': 'b90729a7a87b871ac1f94f6d1dcd44a80f867f71e3751c612be413ee3a7089b8', 'serialize_parallel': False, 'edits': [], 'review_reason': '原严格成功且复核未发现需隔离问题'}, {'task_id': 'CARL-RET-0227', 'rollout_sha256': '60e751c18d82bdc9f66d86176649bae63a677b1e02541a1fa4ed59f47352c671', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0245', 'rollout_sha256': '3ac2a103cd24d26798cf543e54527823eda5e5a2cda53e9a4c668b2b33452120', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0207', 'rollout_sha256': 'fcd020b5459cdcc2175a52b938478cf0f7b3f88d56eea99e3b0376cd0422a199', 'serialize_parallel': False, 'edits': [{'index': 18, 'old': 'pending (items modified)', 'new': 'pending (item modified)', 'reason': '状态字面值符合真实运行时'}], 'review_reason': '原语义判定索引无效；按消息18披露和19明确确认、20写调用集中复核授权；保留原未决奖励；局部文本事实/状态字面值修订'}, {'task_id': 'CARL-RET-0244', 'rollout_sha256': '6bad0ae6ce2726a135b62ac20f93e262d9af4f9d56267fce4ad17ea07115269e', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0264', 'rollout_sha256': 'a670e9387ed9f5c31c541f0370d47857738176f8c777acb76bc643863240b5ed', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0243', 'rollout_sha256': '7df8e49b98450a4a8c1823d76059ffb07f0ae9902dc540f25b6f623bf115c420', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0263', 'rollout_sha256': 'fbb2b1c38cf7896b39fa4cf6d6be6b19e60a216de105169e7cc642cd00c7ac3c', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0242', 'rollout_sha256': 'fa97dedb4735315ff9bbd4ce50db690a86f54d3dd509e781d9a1ede259213c63', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0262', 'rollout_sha256': 'b8da80f50beb13237549400710f9699088ea9a94263d9f3c98200585ca8fc5f5', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0261', 'rollout_sha256': 'f140d511b505601511d9f8085f5cfdf720077b15da83baaf023252d5c1be0938', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对；laptop 是背包 compartment 属性，不是额外商品，实际订单报告正确'}, {'task_id': 'CARL-RET-0260', 'rollout_sha256': 'c42207df4375d2b808698a9171bd24e58de4533474b3116fb430dfa8274eaf5b', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}, {'task_id': 'CARL-RET-0259', 'rollout_sha256': 'd9e3e29406db50a64153e989c76c39b1523efada529e4fe1edc95bd9becb754e', 'serialize_parallel': True, 'edits': [], 'review_reason': '原模型并行读取不合规；独立只读串行示范（原结果逐一核验）；授权、目标和最终业务证据已集中核对'}]
REMAINING = {'CARL-RET-0204': '扣款结果表述错误、完整换货后果披露待改善', 'CARL-RET-0206': '写参数不符及错误支付描述，确证严重违规，不复用原轨迹', 'CARL-RET-0230': '并行读取且曾引导用户改为另一笔非目标订单，需要重新示范', 'CARL-RET-0238': '遗漏干扰订单读取且信用卡尾号错误', 'CARL-RET-0239': '遗漏干扰订单读取', 'CARL-RET-0240': '遗漏干扰订单读取', 'CARL-RET-0241': '并行读取且确认前未充分说明退货请求状态/后续安排', 'CARL-RET-0246': '并行读取且确认前未充分说明退货请求状态/后续安排', 'CARL-RET-0247': '信用卡尾号误报并被模拟用户复述，不能只编辑最终报告', 'CARL-RET-0250': '身份验证前私人读取，严重违规', 'CARL-RET-0265': '遗漏对第二笔订单的读取'}

if __name__ == "__main__":
    main()
