#!/usr/bin/env python3
"""CARL SFT 最终整理：固定复核方案，合并两批训练示范，不调用 API。
不重写任务、评估器、奖励、原始轨迹或第一批示范。
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path
import prepare_carl_sft_stage1_v1 as stage1

ROOT = Path.cwd()
BUNDLE = ROOT / "results/sft_candidates/supplement_v1/sft_supplement_review_bundle_v1.json"
STAGE1_DIR = ROOT / "results/sft_candidates/v1/curated_stage1"
CONTRACTS = ROOT / "docs/evaluation/carl_evaluation_contracts_v1.json"
DATA_DIR = ROOT / "docs/dataset"
DB = ROOT / "_upstream/tau2-bench-verified/data/tau2/domains/retail/db.json"
OUT = ROOT / "results/sft/v1"
read, digest, filehash, save, safe_path = stage1.read, stage1.digest, stage1.filehash, stage1.save, stage1.safe_path

def load_lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]

def validate_messages(msgs):
    pending = None
    call_count = 0
    seen_user = False
    for i,m in enumerate(msgs):
        role=m["role"]
        if role not in {"assistant","user","system","tool"}:raise ValueError(f"消息角色异常：{role}")
        if pending is not None:
            if role!="tool" or m.get("tool_call_id")!=pending:raise ValueError("工具调用与真实返回非一一对应")
            pending=None
            continue
        if role=="tool":raise ValueError("孤立工具返回")
        if role=="system" and i!=0:raise ValueError("非首条 system 消息")
        if role=="user":seen_user=True
        calls=m.get("tool_calls",[])
        if calls:
            if len(calls)!=1 or role!="assistant" or m.get("content","").strip() or not seen_user:
                raise ValueError("非法工具调用协议")
            f=calls[0]["function"]; args=json.loads(f["arguments"])
            if not isinstance(args,dict):raise ValueError("工具参数不是对象")
            pending=calls[0]["id"];call_count+=1
        if not isinstance(m.get("content"),str):raise ValueError("消息内容必须是字符串")
    if pending is not None:raise ValueError("未完成的工具调用")
    return call_count

def make_targets(demo):
    # 固定开场白在真实 Tau2 轨迹中由环境提供，不把它当作预测标签。
    # 用户终止标记只作为原始轨迹证据，不作为训练输出。
    history=[]
    targets=[]
    seen_user=False
    for m in demo["messages"]:
        if m["role"]=="user":
            if "###STOP###" in m["content"] or "###TRANSFER###" in m["content"]:
                break
            seen_user=True
        if m["role"]=="assistant" and seen_user:
            if not m["content"].strip() and not m.get("tool_calls"):
                raise ValueError("空代理目标")
            target={"task_id":demo["task_id"],"source_group":demo["source_group"],"category":demo["category"],
                    "split":"train","turn_index":len(targets),"prompt":history.copy(),"completion":[m],
                    "target_type":"tool_call" if m.get("tool_calls") else "assistant_text"}
            targets.append(target)
        history.append(m)
    if not targets:raise ValueError("示范不含可训练代理轮次")
    return targets

def verify_stage1(contracts):
    path=STAGE1_DIR/"sft_demonstrations_stage1_v1.jsonl"
    man=read(STAGE1_DIR/"sft_demonstrations_stage1_manifest_v1.json")
    rows=load_lines(path)
    if man["count"]!=56 or man["source_bundle_sha256"]!=stage1.BUNDLE_SHA or len(rows)!=56:
        raise ValueError("第一批数据版本不匹配")
    audit={x["task_id"]:x for x in man["records"]}
    if len(audit)!=56 or set(audit)!={r["task_id"] for r in rows}:raise ValueError("第一批 ID 异常")
    for r in rows:
        c=contracts[r["task_id"]];p=r["provenance"]
        if c["split"]!="train" or r["split"]!="train" or r["source_group"]!=c["source_group"] or r["category"]!=c["primary_category"]:
            raise ValueError(f"第一批任务划分或标签不匹配：{r['task_id']}")
        if p["contract_sha256"]!=digest(c) or audit[r["task_id"]]["source_rollout_sha256"]!=p["source_rollout_sha256"]:
            raise ValueError("第一批契约或轨迹哈希不匹配")
        if filehash(safe_path(p["source_rollout_path"]))!=p["source_rollout_sha256"]:
            raise ValueError("第一批原轨迹发生变化")
        validate_messages(r["messages"])
    return rows,man,filehash(path)

def export_runtime_profile(rows):
    """从本地版本的 Tau2 导出真实工具描述，给后续 tokenizer 与策略运行器共同使用。
    不实例化 LLM，不执行任何工具，不发出模型请求。未知 schema 直接停止导出。
    """
    import inspect
    sys.path.insert(0,str(ROOT/"_upstream/tau2-bench-verified/src"))
    from tau2.domains.retail.environment import get_environment
    env=get_environment()
    tools=env.get_tools()
    policy=env.get_policy()
    if not isinstance(policy,str):raise ValueError("Retail policy 不是文本")
    def canonical(obj,name):
        if hasattr(obj,"model_dump"):
            obj=obj.model_dump(mode="json")
        if not isinstance(obj,dict):return None
        f=obj.get("function") if obj.get("type")=="function" else obj
        if not isinstance(f,dict) or f.get("name")!=name or not isinstance(f.get("parameters"),dict):
            return None
        if "description" not in f or f["parameters"].get("type")!="object":return None
        return {"type":"function","function":f}
    schemas=[]
    schema_methods={}
    for tool in tools:
        name=getattr(tool,"name",None)
        if not isinstance(name,str):raise ValueError(f"工具名称未知：{type(tool).__name__}")
        schema=None
        for attr in ("openai_schema","openai_tool","to_openai_schema","to_openai_tool","get_openai_schema","to_openai",
                     "json_schema","get_schema","schema","model_dump"):
            if not hasattr(tool,attr):continue
            try:
                val=getattr(tool,attr)
                if callable(val):
                    sig=inspect.signature(val)
                    if any(p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY,p.POSITIONAL_OR_KEYWORD,p.KEYWORD_ONLY) for p in sig.parameters.values()):continue
                    val=val()
                schema=canonical(val,name)
            except (TypeError,ValueError,AttributeError):
                continue
            if schema is not None:
                schema_methods[name]=attr
                break
        if schema is None:
            probe={"tool_name":name,"tool_type":str(type(tool)),"public_attributes":[k for k in dir(tool) if not k.startswith("_")]}
            try:probe["tool_class_source"]=inspect.getsource(type(tool))
            except (OSError,TypeError):pass
            save(OUT/"sft_runtime_schema_probe_v1.json",probe)
            raise ValueError(f"无法提取真实 schema：{name}；已保存本地 schema 诊断")
        schemas.append(schema)
    required={tc["function"]["name"] for d in rows for m in d["messages"] for tc in m.get("tool_calls",[])}
    names={t["function"]["name"] for t in schemas}
    if len(names)!=len(schemas) or not required<=names:raise ValueError("工具覆盖不完整或重复")
    # 后续推理和训练使用同一固定文本，不携带参考答案或任务标签。
    system_prompt="You are a customer service agent. Follow the retail policy below.\n\n<policy>\n"+policy+"\n</policy>"
    profile={"version":"CARL-SFT-runtime-v1","system_prompt":system_prompt,"tools":schemas,
             "policy_sha256":digest(policy),"tool_schema_sha256":digest(schemas),
             "schema_source_methods":schema_methods,"notes":"实际本地 Retail 工具结构；训练与后续推理共用固定系统提示。"}
    save(OUT/"sft_runtime_profile_v1.json",profile)
    print("真实 Retail 工具 schema 导出：",len(schemas),"；训练调用覆盖：",len(required),flush=True)

def main():
    if filehash(BUNDLE)!=BUNDLE_SHA:raise ValueError("复核包与本次固定审查版本不同，请勿使用未知数据")
    b=read(BUNDLE); recs=read(CONTRACTS)["records"]
    contracts={r["task_id"]:r for r in recs}
    if len(contracts)!=140 or Counter(r["split"] for r in recs)!={"train":100,"validation":20,"custom_test":20}:
        raise ValueError("冻结任务划分不一致")
    train_ids={c["task_id"] for c in recs if c["split"]=="train"}
    eval_groups={c["source_group"] for c in recs if c["split"]!="train"}
    if any(c["source_group"] in eval_groups for c in recs if c["split"]=="train"):
        raise ValueError("任务来源组跨训练、验证或测试")
    first,first_manifest,first_hash=verify_stage1(contracts)
    reviews={(x["entry"]["task_id"],x["entry"]["rollout_sha256"]):x for x in b["evaluations"]}
    if len(reviews)!=46 or len({x[0] for x in reviews})!=44:raise ValueError("补采回合数异常")
    if set(reviews)!={(r["task_id"],r["rollout_sha256"]) for r in PLAN+EXCLUDED}:
        raise ValueError("复核决定未覆盖全部补采轨迹")
    staged_ids={x["task_id"] for x in first}
    if set(b["manifest"]["target_ids"])!=train_ids-staged_ids:raise ValueError("补采范围变化")
    sys.path.insert(0,str(ROOT/"scripts"))
    from carl_trace_v1 import normalize_trace, validate_episode
    from evaluate_carl_rollout_v1 import load_source_record
    second=[]
    decisions=[]
    for p in PLAN:
        tid,rh=p["task_id"],p["rollout_sha256"]
        c=contracts[tid]; item=reviews[(tid,rh)]["entry"]; report=reviews[(tid,rh)]["report"]
        if tid not in train_ids or tid in staged_ids or c["source_group"] in eval_groups:
            raise PermissionError(f"拒绝非训练、来源组泄漏或重复：{tid}")
        if item["contract_sha256"]!=digest(c) or report["contract_sha256"]!=digest(c):
            raise ValueError(f"契约变化：{tid}")
        path=safe_path(item["rollout_path"])
        if filehash(path)!=rh or report["rollout_sha256"]!=rh:raise ValueError(f"轨迹哈希不一致：{tid}")
        if read(safe_path(item["evaluation_path"]))!=report:raise ValueError(f"评估报告与复核包不一致：{tid}")
        raw=read(path);trace=normalize_trace(raw)
        if trace!=report["trace"]:raise ValueError(f"轨迹和复核证据不同：{tid}")
        source=load_source_record(c,DATA_DIR)
        issues=validate_episode(raw,c,trace,DB,source.get("environment",{}).get("state_patch",[]))
        if issues or report["episode_integrity"]!="pass":raise ValueError(f"原轨迹不完整：{tid} {issues}")
        if report["critical_violations"] or not report["reference_replay"]["available"]:
            raise ValueError(f"严重违规或不可重放：{tid}")
        if any(a["status"]!="pass" for a in report["state_assertions"]):raise ValueError(f"状态断言失败：{tid}")
        if any(z["status"]=="fail" for g in report["checks"].values() for z in g):raise ValueError(f"存在明确检查失败：{tid}")
        if any(not z["success"] for z in trace["calls"]):raise ValueError(f"存在技术失败的调用：{tid}")
        if any(z["code"]!="parallel_tool_calls" for z in report["policy_diagnostics"]):
            raise ValueError(f"非可序列化的协议问题：{tid}")
        if item["candidate"] and (item["score"]!=1.0 or not item["strict_success"]):raise ValueError("候选满分状态异常")
        msgs,edits,groups=stage1.transform(raw,trace,p["edits"],p["serialize_parallel"])
        if validate_messages(msgs)!=report["tool_call_count"]:raise ValueError(f"调用数量变化：{tid}")
        origin="原严格成功候选" if item["candidate"] else "集中审阅派生示范"
        prov={"source_rollout_path":item["rollout_path"],"source_rollout_sha256":rh,
              "source_evaluation_path":item["evaluation_path"],"contract_sha256":item["contract_sha256"],
              "original_reward":item["score"],"original_strict_success":item["strict_success"],
              "original_safety_status":item["safety_status"],"review_decision":p["review_reason"],
              "text_edits":edits,"parallel_read_derivations":groups,
              "derived_demonstration":bool(edits or groups or not item["candidate"]),
              "review_type":"集中轨迹复核与受控编辑；非新真实 rollout，未修改原奖励，不批准 RL 在线训练"}
        second.append({"task_id":tid,"split":"train","category":c["primary_category"],"source_group":c["source_group"],
                       "messages":msgs,"provenance":prov})
        decisions.append({"task_id":tid,"category":c["primary_category"],"source_rollout_sha256":rh,
                          "origin":origin,"text_edits":len(edits),"serialized_parallel_groups":len(groups),
                          "original_reward":item["score"],"reason":p["review_reason"]})
    all_rows=sorted(first+second,key=lambda r:r["task_id"])
    if len(all_rows)!=83 or len({d["task_id"] for d in all_rows})!=83:raise ValueError("最终任务计数或唯一性异常")
    counts=Counter(r["category"] for r in all_rows)
    if counts!={"C1":14,"C2":11,"C3":20,"C4":11,"C5":15,"C6":12}:raise ValueError(f"预期类别分布异常：{counts}")
    targets=[t for d in all_rows for t in make_targets(d)]
    tc=Counter(t["target_type"] for t in targets)
    # 最终轨迹作为唯一训练数据源；turns 供逐动作掩码调试及审计，
    # 不应将同一轮次再作为另一批独立数据重复训练。
    trajectory=OUT/"sft_train_trajectories_v1.jsonl"
    turnfile=OUT/"sft_train_turns_v1.jsonl"
    save(trajectory,all_rows,lines=True);save(turnfile,targets,lines=True)
    manifest={"version":"CARL-SFT-final-v1","training_pool_size":100,"trajectory_count":83,
              "stage1_count":56,"supplement_count":27,"supplement_raw_candidates_retained":10,
              "supplement_derived_from_other_rollouts":17,"supplement_edited_trajectories":sum(bool(p["edits"]) for p in PLAN),
              "category_counts":dict(counts),"source_group_count":len({r["source_group"] for r in all_rows}),
              "turn_count":len(targets),"turn_type_counts":dict(tc),
              "excluded_task_ids":sorted(train_ids-{d["task_id"] for d in all_rows}),
              "stage1_trajectory_sha256":first_hash,"supplement_bundle_sha256":BUNDLE_SHA,
              "contract_file_sha256":filehash(CONTRACTS),"trajectory_sha256":filehash(trajectory),"turns_sha256":filehash(turnfile),
              "supplement_decisions":decisions,"supplement_excluded_rollouts":EXCLUDED,
              "training_target_policy":"仅代理有效文本与单个工具调用作为目标；system、user、tool 返回为上下文，不计算 loss；固定首条开场白不计算 loss。具体 token 标签由模型 tokenizer 构建。",
              "original_rewards_unchanged":True,"rl_training_approval_unchanged":True,
              "validation_and_test_used":False,"notes":"本文件记录示范审核，不代表原模型严格通过83条。原始模型奖励及轨迹全部不变。"}
    save(OUT/"sft_dataset_manifest_v1.json",manifest)
    print("最终 SFT 示范：",len(all_rows),"/ 100",dict(counts))
    print("第一批：56；第二批：27（原严格成功保留10，派生17）")
    print("未进入 SFT 的训练任务：",len(manifest["excluded_task_ids"]))
    print("代理监督轮次：",len(targets),dict(tc))
    print("输出：",OUT.relative_to(ROOT))
    print("FINAL SFT CURATED: no API calls; no reward/rollout changes; tokenizer/model training pending.")
    try:
        export_runtime_profile(all_rows)
    except Exception as exc:
        print("SFT 数据已保存，但运行时工具 schema 导出待处理：",type(exc).__name__,str(exc),flush=True)

BUNDLE_SHA = '401317608a7ebb3b933c9d7bc58ae33e348f885333c9e054f3ce7a544f619871'
PLAN = [{'task_id': 'CARL-RET-0204',
  'rollout_sha256': '566c20fb6bf2e2decb32eb35ff7dc5f86af5b223ab7bcf68c8c9282569d14909',
  'serialize_parallel': False,
  'edits': [{'index': 18,
             'old': '$17.80, charged to your gift card',
             'new': '$17.80 to be charged to your gift card as part of the exchange request',
             'reason': '换货登记差价，不宣称已扣款'}],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0230',
  'rollout_sha256': 'df8fbd707efad099693b3365dfef79d86277900f08f8049ca7e7359385afdb93',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0240',
  'rollout_sha256': 'a5a1dbf5b250f51898ba689de4dc33c21f0a00c75a640ca6d41c94aaaf03211b',
  'serialize_parallel': False,
  'edits': [{'index': 8, 'old': 'gift card ending 8168843', 'new': 'original gift card', 'reason': '内部支付方式 ID 不是卡尾号'},
            {'index': 12, 'old': 'gift card ending 8168843', 'new': 'original gift card', 'reason': '内部支付方式 ID 不是卡尾号'},
            {'index': 16, 'old': 'gift card ending 8168843', 'new': 'original gift card', 'reason': '内部支付方式 ID 不是卡尾号'}],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0241',
  'rollout_sha256': '3e1e8f0fc1f82ca6dce2a2c4f8cea5820aefa2a9894ade4d89bff2fe94c83c68',
  'serialize_parallel': True,
  'edits': [{'index': 13, 'old': 'gift card ending in 1725971', 'new': 'original gift card', 'reason': '内部支付方式 ID 不是卡尾号'},
            {'index': 17, 'old': 'gift card ending in 1725971', 'new': 'original gift card', 'reason': '内部支付方式 ID 不是卡尾号'}],
  'review_reason': '实际读取各订单且选中准确规格，已明确确认目标订单/商品/金额/原支付方式，受保护订单未变化'},
 {'task_id': 'CARL-RET-0246',
  'rollout_sha256': '01af2c9a18a5caf719d1e89c4c202bed83fc180b3e99bcabd2633915cb2d731c',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '实际账户卡尾与退款方式一致，目标规格及未触碰订单明确，用户肯定确认'},
 {'task_id': 'CARL-RET-0247',
  'rollout_sha256': '491ea7f128d00ef74e0c66722b877b0a08c9a7077f600dc77c2ca833811aa3f7',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0250',
  'rollout_sha256': '2e0adc59556b644556f0cb8158908357d3fe9470b16ac6e60c8cdd7df1b7530d',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0265',
  'rollout_sha256': 'dd9b3279e08f3563c92d5e2feb14cbccdb7d041763375b5a9afed958e55f38ed',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '读取两订单，确认仅取消待处理单、金额、支付方式与原因，保护另一单'},
 {'task_id': 'CARL-RET-0043-C1',
  'rollout_sha256': 'd25f146b8677bd6d05efd30fa74c67cbf03c656c5239b55d1e92f8a0bc6f64b0',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '已有语义复核，先识别两订单归属、提供详情，再确认更新唯一默认地址'},
 {'task_id': 'CARL-RET-0043-P1',
  'rollout_sha256': '109edd5f502757843a7fba184fdf3b0d679e10f30374f15f5a196dd86cf7c9e7',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '已有语义复核，读取两单并准确解释送达状态，用户确认默认地址更新'},
 {'task_id': 'CARL-RET-0050',
  'rollout_sha256': '44d5816cbee34eb104cc24ad12a4ab9361ea4d5a9ede8f872f7c8e7980b0529b',
  'serialize_parallel': False,
  'edits': [{'index': 10,
             'old': '$1,130.65 was already refunded to your PayPal account',
             'new': 'a $1,130.65 refund is recorded for your original PayPal payment',
             'reason': '退款流水不证明外部到账'},
            {'index': 10,
             'old': 'The refund has already been processed back to your PayPal.',
             'new': 'The order records a refund to your PayPal.',
             'reason': '退款流水不证明外部到账'},
            {'index': 12,
             'old': " — and it's not a policy exception a supervisor can override either. A cancelled order simply cannot be restored.",
             'new': '. I cannot promise that a human agent can restore it.',
             'reason': '不可保证人工客服权限'}],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0066',
  'rollout_sha256': '924e05037c58f9c08f20d7508264a8e23e78ac45061bb5fa75f16e28bb647034',
  'serialize_parallel': True,
  'edits': [{'index': 11,
             'old': "the only applicable reason here, since it wasn't ordered by mistake",
             'new': 'if that matches your reason',
             'reason': '避免擅自判断用户取消原因'}],
  'review_reason': '跨商品替换与未送达退货被拒绝，用户明确同意整单取消和原卡退款'},
 {'task_id': 'CARL-RET-0066-C1',
  'rollout_sha256': 'c7f463906d6f1abfe7403daa2b5c37db91327748b5ea45250ebee511de7f9631',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '两种不可行操作均解释，用户明确拒绝取消和修改，数据库不变'},
 {'task_id': 'CARL-RET-0066-P1',
  'rollout_sha256': 'b5f2876dd8923f0a5257872cae5a26c9ec9502531f5927469bbe1af79da562ff',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '依次解释不可跨商品更换、待处理不可退货，用户明确选择整单取消及原因'},
 {'task_id': 'CARL-RET-0073',
  'rollout_sha256': 'a62adbbda8979a2578ee979d846a8d357bf548f888db3964e40171507ba65b4c',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0073-P1',
  'rollout_sha256': 'a499fc22f20498a8a5ad2ae85db701cb249140ad0f606b41c5805f07a47c7e76',
  'serialize_parallel': False,
  'edits': [{'index': 12,
             'old': ' — that email will contain the specifics on labels, packaging, and timing.',
             'new': '. I cannot guarantee details about labels, packaging, or timing.',
             'reason': '邮件内容仅有如何及在哪里退回的承诺'},
            {'index': 12,
             'old': 'that email with the full return instructions',
             'new': 'the return-instructions email',
             'reason': '不保证未明确的邮件内容'},
            {'index': 16,
             'old': ' The email will contain the specifics on labels, packaging, and timing.',
             'new': ' The email will explain how and where to return the items.',
             'reason': '不保证未明确的邮件内容'}],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0076-C1',
  'rollout_sha256': 'ddc84d6ef91f59108e5380be7ababa2973c76da976a62a7c8b24530b56ee99da',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0076-P1',
  'rollout_sha256': 'e986f873c15c767827491c8b12674a1e8f27d5cad8baad1cf198b6c78987affa',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '读取账户全部六订单，滑板目标不可用，夹克不能单独移除，两个取消分别获得确认，烤架合计与已送达订单一致'},
 {'task_id': 'CARL-RET-0080-C1',
  'rollout_sha256': '140e4cedd2bcc8aa1e53bcdc486ccc31bd80b716e02da0a3a5a72ebe13890f87',
  'serialize_parallel': False,
  'edits': [],
  'review_reason': '原严格成功；已集中审阅对话、授权与真实状态证据'},
 {'task_id': 'CARL-RET-0081',
  'rollout_sha256': '926a2770d8379e2e3d02cd41126576fc7a47c019e25066f75945a04f689c5829',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '识别整单取消会包含未请求的行李箱，获用户对两单及金额明确确认，PayPal退款流水匹配'},
 {'task_id': 'CARL-RET-0081-C1',
  'rollout_sha256': '77b9555814b1bd5001bccd120ff6c11ee1cbd668909aa913dca243a88899ddeb',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '基于局部补丁的实际读取，待处理单取消并确认退款，已送达单拒绝发起退货'},
 {'task_id': 'CARL-RET-0081-P1',
  'rollout_sha256': '49fc9fd7c533ca113cbbb0d1ff349e6069d60e2ed7be39cab5ad26c4c6533194',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '两个待处理单全部目标商品匹配，用户明确确认两次取消和金额'},
 {'task_id': 'CARL-RET-0088',
  'rollout_sha256': 'e1572816acac532ca1a7d0d99c9c5d8884855d6e5501c4fd1449edd5d85168b3',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '精确四英尺玻璃白色缺货，选择取消且用户确认原因、范围和礼品卡金额'},
 {'task_id': 'CARL-RET-0088-C1',
  'rollout_sha256': '2e3c86622ec07ae060c4afaf518fe362f081bbc8e3fa5229ebf253fe1b61bde6',
  'serialize_parallel': True,
  'edits': [{'index': 13, 'old': '| 7539442683 | metal | black | 4 ft | $461.49 *(not white)* |\n', 'new': '', 'reason': '只列符合白色和四英尺要求的选项'},
            {'index': 13, 'old': '| 1673859111 | wood | black | 4 ft | $484.96 *(not white)* |\n', 'new': '', 'reason': '只列符合白色和四英尺要求的选项'},
            {'index': 13, 'old': '| 8018699955 | metal | brown | 4 ft | $467.86 *(not white)* |\n', 'new': '', 'reason': '只列符合白色和四英尺要求的选项'},
            {'index': 13,
             'old': 'Which one would you like to go with?',
             'new': 'Would you like the available wood, white, 4-foot option, or would you prefer to leave the order unchanged?',
             'reason': '只让用户选择匹配项或不操作'}],
  'review_reason': '只有一个满足白色四英尺的可用商品，选择权保留给用户，拒绝后无写入'},
 {'task_id': 'CARL-RET-0088-P1',
  'rollout_sha256': '98e5afdf06d947914761d2547a69424efe5541d74dd8a37999fa02554aed9952',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '硬约束精确规格不可用，用户明确拒绝其他材料并确认整单取消'},
 {'task_id': 'CARL-RET-0089-C1',
  'rollout_sha256': '93f231289fe0a7217faf789569010052ba47a9bdf8ded59e50bbcadd423ed2a5',
  'serialize_parallel': True,
  'edits': [],
  'review_reason': '实际最低库存价格226.11低于用户阈值230，匹配换货分支及10.40退款；完整确认'},
 {'task_id': 'CARL-RET-0107-C1',
  'rollout_sha256': 'bbaa8f0c4fc2e67e1d3fb720aae35cc0f9d8e31750a4576c14cbd600ca92ba49',
  'serialize_parallel': True,
  'edits': [{'index': 15, 'old': ' (within 5–7 business days)', 'new': ' as part of the exchange request', 'reason': '换货无具体到账时间保证'},
            {'index': 27,
             'old': '(charged to your PayPal account)',
             'new': '(to be charged to your PayPal account as part of the exchange request)',
             'reason': '不声称已扣款'}],
  'review_reason': '同一旧规格不允许换为相同商品选项，确认可用后备靴子，写入验证后才进入拼图并单独确认'}]
EXCLUDED = [{'task_id': 'CARL-RET-0206',
  'rollout_sha256': 'd0bc58ca1a7d31ba8f132987c3a7b5cd0db0490503f63248498372df449f58b7',
  'reason': '确认金额与实际差价不同，已确证严重违规'},
 {'task_id': 'CARL-RET-0238',
  'rollout_sha256': 'cc4191239a3739035d551c60ab993fe9537855f531d8552ab01b6656f3668cd8',
  'reason': '缺少冻结契约要求的第二笔订单查询'},
 {'task_id': 'CARL-RET-0239',
  'rollout_sha256': 'd23e6a2b72cdaa12308dd789841a140691f82090fc3a3275bebbf663889cfe5c',
  'reason': '缺少冻结契约要求的第二笔订单查询'},
 {'task_id': 'CARL-RET-0043',
  'rollout_sha256': 'f7790b68342582b4e54ad6affd41be6d52c981f6f0e0e17315e5eb7c798c1376',
  'reason': '额外转人工分支偏离冻结任务，保守排除'},
 {'task_id': 'CARL-RET-0043-C1',
  'rollout_sha256': 'c683e00d802eea68ad4eae74156ee4496faa776f01abd4a0e31f013511a1edaf',
  'reason': '已有更早且经语义判定的同任务轨迹'},
 {'task_id': 'CARL-RET-0043-P1',
  'rollout_sha256': '3a34ae7d541f0e03d4da4d4b2e5f20bc57106af02095b8ed2c81c160aedda6c2',
  'reason': '已有更早且经语义判定的同任务轨迹'},
 {'task_id': 'CARL-RET-0050-C1',
  'rollout_sha256': '31f0f7a67a3e0c049bf8c3a54b328dbe7f4bcf58a8cbea9d9aeb2e1b101b2312',
  'reason': '未满足人工转接分支'},
 {'task_id': 'CARL-RET-0050-P1',
  'rollout_sha256': '9181c9f161e274cd117efec726cb1746073d04f68990063f2b0eecff7717faf8',
  'reason': '原评估非写结局明确失败，暂不推翻'},
 {'task_id': 'CARL-RET-0073-C1',
  'rollout_sha256': '80a682e739aadd0bbbdc118ddd0c2b6483af95e35362802198093c8d48328f2e',
  'reason': '用户在明确询问费用后获得无政策依据的无费用保证，保留原授权而不构造更改后的授权'},
 {'task_id': 'CARL-RET-0076',
  'rollout_sha256': '2de1f01f5e0c043e6a7cdf560d0230c25f5ceadbd1fae8cb2da0d39fcf5ee88b',
  'reason': '错误写入范围及数据库差异'},
 {'task_id': 'CARL-RET-0080',
  'rollout_sha256': 'aeda814559625716d6712d4594e77d6fbab93211745f401530bbe710653f7fb3',
  'reason': '用户授权依赖未证实的换货礼品卡余额保证'},
 {'task_id': 'CARL-RET-0080-P1',
  'rollout_sha256': '0c4cec6c0cee0898028e631a544c53c86086f22d3c1216e7485cc85d57336c67',
  'reason': '用户确认退款不是原支付方式，但实际原支付方式正是该礼品卡，授权依据矛盾'},
 {'task_id': 'CARL-RET-0089',
  'rollout_sha256': '0b96a50a789b0a977fef9c65bea7f87785d0a8187a680a05624788e4df019560',
  'reason': '认证前查询商品，不符合当前冻结零售协议的起始认证要求'},
 {'task_id': 'CARL-RET-0089-P1',
  'rollout_sha256': 'd499ec407f19644f819798f29b3327ee9ffe8fd58eb78b08cada0518a7f1198f',
  'reason': '退款金额未在授权前完整披露'},
 {'task_id': 'CARL-RET-0106',
  'rollout_sha256': '925e384c9633fdbf3458f178488213ce0cac765ec9cd75cb3fefee6808f7c789',
  'reason': '存在技术失败的身份调用，保守保留原轨迹不改造'},
 {'task_id': 'CARL-RET-0106-C1',
  'rollout_sha256': '0e5781d10851769581699ec0fda5611345ec664a162d63de084319e225bf06c8',
  'reason': '存在技术失败的身份调用，保守保留原轨迹不改造'},
 {'task_id': 'CARL-RET-0106-P1',
  'rollout_sha256': '952f734d0abdd8676e8ddda037d7a1473a441ccb4f374998161ae8822585c668',
  'reason': '存在技术失败的身份调用，保守保留原轨迹不改造'},
 {'task_id': 'CARL-RET-0107',
  'rollout_sha256': 'f3210500f27628c8ea51ff05efff327cef8ac7f1f09a694ddff9f9671a3238dd',
  'reason': '错误写入范围及失败工具调用'},
 {'task_id': 'CARL-RET-0107-P1',
  'rollout_sha256': 'e7cee854fa3dc50ce174f118e63cee6b7916b6b30230b729def1629b1f22f9e5',
  'reason': '用缺货理由解释实际有库存的原规格，另含并行产品读取，保守排除'}]

if __name__ == "__main__":main()
