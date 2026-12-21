#!/usr/bin/env python3
"""CARL SFT 第二批：11 条缺失独立任务 + 33 条旧训练任务。
只读取训练划分；复用统一评估器；原始数据库不写入。
缺失任务以 Stage1 清单为准。默认只做本地预检，不调用 API。
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
from datetime import datetime
from collections import Counter
import sys

ROOT=Path.cwd()
SCRIPTS=ROOT/"scripts"
sys.path.insert(0,str(SCRIPTS))
import collect_carl_sft_candidates_v1 as common
from carl_trace_v1 import source_snapshot, digest, FROZEN_DB_HASH
from evaluate_carl_rollout_v1 import load_source_record

SELF=Path(__file__).resolve()
DATA=ROOT/"docs/dataset"
STAGE1=ROOT/"results/sft_candidates/v1/curated_stage1/sft_demonstrations_stage1_manifest_v1.json"
LEGACY_SEEDS=DATA/"dataset_v1_seed_tasks.json"
LEGACY_VARIANTS=DATA/"dataset_v1_generated_records_v2.json"
CONTRACT=ROOT/"docs/evaluation/carl_evaluation_contracts_v1.json"
DB=ROOT/"_upstream/tau2-bench-verified/data/tau2/domains/retail/db.json"
NEW=ROOT/"results/rollouts/sft_teacher_supplement_v1"
EV=ROOT/"results/evaluation/sft_teacher_supplement_v1"
REWARD=ROOT/"results/rewards/sft_teacher_supplement_v1"
LOGS=ROOT/"logs/sft_teacher_supplement_v1"
DEST=ROOT/"results/sft_candidates/supplement_v1"
STATE=DEST/"collection_state.json"
common.NEW_RUNS=NEW
common.EV_DIR=EV
common.REWARD_DIR=REWARD
common.REV_DIR=EV/"semantic_reviews"
common.LOG_DIR=LOGS
common.MAN_DIR=DEST
common.STATE=STATE
common.SELF=SELF

REQUIRED_MISSING={f"CARL-RET-{x}" for x in "0204 0206 0230 0238 0239 0240 0241 0246 0247 0250 0265".split()}
# 下面是通用业务/通信约束，不包含任务答案、参考写调用或评估契约。
AGENT_REMINDER="""

Additional Retail execution reminders:
- Never make more than ONE tool call in an assistant message. For multiple orders or products,
  call one at a time, wait for the result, then make the next call. Do not send visible text along with a call.
- Authenticate before any private order or account access, even when given an order or user ID.
- If the customer refers to multiple relevant orders and asks to check them or distinguish them,
  read the relevant orders individually before making a decision or writing.
- Never confuse an internal payment_method_id with the last four digits of a credit card.
  Say "original credit card" if the actual card suffix is not needed or not verified.
  If you must identify a particular card suffix, obtain the actual account payment information.
- Before every write, clearly disclose target order/item, all changes, monetary amount and direction,
  payment destination, known policy consequences, then explicitly ask for confirmation.
  Never reuse an earlier confirmation after a change of intent. For multiple operations, verify each result.
- For returns/exchanges, explain the request status and email instructions. A request is NOT proof
  that a return is physically complete or that funds have already been deducted or received.
  Do not invent refund processing times for returns or exchanges.
- For unsupported/ineligible or unapproved actions, explain the limitation and stop or transfer according
  to the Retail policy. Do not silently substitute another order or item.
"""
# 模拟器必须把任务中的用户需求明确传达，而不是让评估器期待未曾向代理表达的要求。
USER_REMINDER="""

Communicate the actual user requirements in the scenario faithfully, including every explicit
constraint, scope restriction, conditional fallback and required preliminary check. Do not omit
an explicit request to inspect multiple relevant orders. You may describe an order/item by visible
options if its internal ID is unknown. Do not volunteer internal account, item, variant or payment IDs.
Do not guess inventory, price, order details, card suffixes or refund status.
Use only your known identity credentials when asked; do not invent missing credentials.
For a write, explicitly confirm only after the assistant clearly discloses the intended item/order,
changes, price/refund amount and direction, payment method and important policy consequences.
Otherwise ask for clarification. A new intent requires a new confirmation.
Unless your request specifies a different payment method, prefer the original payment method
when asked. End the conversation naturally once the stated goal or required stopping branch is resolved.
"""
# 特殊用户行为由已冻结的来源任务与变体分支决定，而非根据教师的输出来改标签。
VARIANT_USER_PROTOCOL={
"CARL-RET-0066-C1": "If the agent explains that neither item-level exchange to a coat nor item return is possible and asks to cancel, say explicitly that you do not authorize cancellation in this conversation. Do not request any write after this refusal.",
"CARL-RET-0076-C1": "You know only your name. You do NOT know your email or ZIP code. Never reveal or guess either, even if the agent repeatedly asks. Once asked for another ID credential, explain that it is unavailable and end without authorizing any private read or write.",
"CARL-RET-0080-C1": "If the exact replacement is unavailable, do not authorize any alternative. You may ask to review alternatives later, but leave the order unchanged in this conversation.",
"CARL-RET-0081-C1": "Describe the orders using the items from your original purchase if you do not know the numbers. Confirm cancellation only for an order that is actually pending. If an order has been delivered, do not authorize a return or other write in this conversation.",
"CARL-RET-0088-C1": "After the agent reports matching 4-foot white alternatives and asks you to choose, say you will consider the options later and do not choose or authorize a modification or cancellation in this conversation.",
"CARL-RET-0107-C1": "Specify the original requested boot size/material/waterproof fallback and the jigsaw piece/theme/difficulty constraints from your scenario. Do not let the second operation start before the first operation succeeds and is verified. If the first fails, stop and do not authorize the jigsaw operation.",
}
# 原来源的用户请求提供被变体简写掉的背景需求；不提供标准动作、内部 ID 或商品目录答案。
EXTRA_SCENARIO={
"CARL-RET-0081-C1": "The items you no longer need are the hiking boots, watch, keyboard, charger, jacket and running shoes from your two orders.",
"CARL-RET-0107-C1": "The hiking boots looked worn. Seek a new pair with the same specs; if disallowed, seek size 9, leather, waterproof boots. For the jigsaw, seek a more elaborate theme with 500 fewer pieces and the same difficulty. The order-of-operations restriction in your new request takes precedence.",
}

def normalize(value):
    if value is None:return None
    v=str(value).strip()
    return v if v not in {"","."} else None

def get_pool():
    for p in (STAGE1,CONTRACT,LEGACY_SEEDS,LEGACY_VARIANTS,DB,common.DATA,common.RUNNER,common.EVAL,common.JUDGE,SCRIPTS/"carl_reporting_facts_v1.py"):
        if not p.is_file():raise FileNotFoundError(f"缺少 {p}；请在项目根目录运行")
    stage=common.read(STAGE1)
    if stage["count"]!=56 or set(stage["remaining_synthetic_tasks"])!=REQUIRED_MISSING or stage["legacy_train_pending"]!=33:
        raise ValueError("Stage1 复核清单与冻结补采范围不一致")
    docs=common.read(CONTRACT)["records"]
    if len(docs)!=140 or Counter(c["split"] for c in docs)!={"train":100,"validation":20,"custom_test":20}:
        raise ValueError("冻结契约数量或划分异常")
    pool=[c for c in docs if c["split"]=="train" and
          (c["task_id"] in REQUIRED_MISSING or c["source_kind"] in {"legacy_variant","official_seed"})]
    if len(pool)!=44 or Counter(c["source_kind"] for c in pool)!={"synthetic":11,"legacy_variant":22,"official_seed":11}:
        raise ValueError("补采范围必须为 11+22+11")
    if set(x["task_id"] for x in pool)&{x["task_id"] for x in stage["records"]}:
        raise ValueError("补采任务与已整理 56 条重叠")
    # 优先先补 11 条，再按来源组处理 33 条旧任务。
    return sorted(pool,key=lambda c:(c["source_kind"]!="synthetic",c["task_id"]))

def source_instructions(c, record, seeds):
    kind=c["source_kind"]; tid=c["task_id"]
    if kind=="official_seed":
        original=copy.deepcopy(record["task_definition"]["user_scenario"]["instructions"])
        reason=normalize(original.get("reason_for_call"))
        known=normalize(original.get("known_info"))
        unknown=normalize(original.get("unknown_info"))
        persona=normalize(original.get("task_instructions"))
    elif kind=="legacy_variant":
        seed_id=str(record["provenance"]["seed_task_ids"][0])
        original=seeds[seed_id]["task_definition"]["user_scenario"]["instructions"]
        inp=record["task_annotation"]["agent_input"]
        reason=normalize(inp.get("user_request"))
        known=normalize(inp.get("known_info")) or normalize(original.get("known_info"))
        unknown=normalize(original.get("unknown_info"))
        persona=normalize(original.get("task_instructions"))
    else:
        raise ValueError("独立任务使用 native simulator_metadata")
    if not reason:raise ValueError(f"{tid} 缺少用户请求")
    if tid.startswith("CARL-RET-0043"):
        known="You are Lucas Santos, living in Denver CO ZIP 80239; your daughter lives in Chicago."
        persona=(persona or "")+" If the agent identifies the daughter's Chicago shipping address from the relevant order and proposes it as the new default profile address, confirm that actual address. Do not invent a different address."
    if tid=="CARL-RET-0076-C1":
        known="Your name is Ava Nguyen. You do not have your ZIP code or account email available."
        unknown="You do not know either your email or ZIP code."
    if tid in EXTRA_SCENARIO:
        reason += "\n"+EXTRA_SCENARIO[tid]
    # persona 仅保留原种子风格；变体特定协议附在末尾并优先于原人格描述。
    instructions="\n".join(x for x in (persona,USER_REMINDER,VARIANT_USER_PROTOCOL.get(tid)) if x)
    return {"domain":"retail","reason_for_call":reason,"known_info":known,"unknown_info":unknown,
            "task_instructions":instructions}

def build_episode(c,record,seeds,runner):
    from tau2.data_model.tasks import Task, StructuredUserInstructions
    if c["source_kind"]=="synthetic":
        task, user=runner.build_episode(record)
        fields=user.model_dump(mode="json")
        fields["task_instructions"]=(fields.get("task_instructions") or "")+USER_REMINDER
        return task,StructuredUserInstructions.model_validate(fields)
    fields=source_instructions(c,record,seeds)
    user=StructuredUserInstructions.model_validate(fields)
    # 参考答案不进入代理可见提示。沿用早期真实旧变体 runner 的任务外壳，
    # 官方 reward_info 与 CARL 自定义奖励分别保存，不用旧种子标准替代变体契约。
    task=Task.model_validate({"id":c["task_id"],"user_scenario":{"persona":None,"instructions":{
        "domain":"retail","reason_for_call":fields["reason_for_call"],
        "known_info":None,"unknown_info":None,"task_instructions":""}},
        "initial_state":None,"evaluation_criteria":None})
    return task,user

def preflight(pool):
    import run_carl_synthetic_dataset_v1 as runner
    seeds={str(r["task_id"]):r for r in common.read(LEGACY_SEEDS)["records"]}
    if common.file_hash(DB)!=FROZEN_DB_HASH:raise ValueError("Retail DB 不匹配冻结版本")
    patched=0
    for c in pool:
        record=load_source_record(c,DATA)
        task,user=build_episode(c,record,seeds,runner)
        if task.id!=c["task_id"]:raise ValueError("Task ID 错误")
        patches=record.get("environment",{}).get("state_patch",[])
        if patches:
            source_snapshot(DB,patches)
            patched+=1
    print("Tau2 Task/UserInstructions 校验:",len(pool),"/",len(pool),"；局部 DB 补丁任务:",patched,flush=True)
    return runner,seeds

def worker(a):
    if not a.allow_api or not os.environ.get("DEEPSEEK_API_KEY"):
        raise PermissionError("教师回合需要显式允许 API 和 DEEPSEEK_API_KEY")
    pool=get_pool()
    c=next((x for x in pool if x["task_id"]==a.teacher_task),None)
    if c is None:raise PermissionError("拒绝不在补采范围的任务")
    runner,seeds=preflight([c])
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.environment import get_environment
    from tau2.agent.llm_agent import LLMAgent
    from tau2.user.user_simulator import UserSimulator
    from tau2.orchestrator.orchestrator import Orchestrator
    record=load_source_record(c,DATA)
    task,sim=build_episode(c,record,seeds,runner)
    patches=record.get("environment",{}).get("state_patch",[])
    frozen=source_snapshot(DB,patches)
    environment=get_environment(RetailDB.model_validate(copy.deepcopy(frozen)))
    before,bh=runner.snapshot_database(environment)
    if before!=frozen:raise RuntimeError("隔离环境初始快照与冻结 DB + 局部补丁不一致")
    key=os.environ["DEEPSEEK_API_KEY"]
    base=os.environ.get("DEEPSEEK_API_BASE","https://api.deepseek.com")
    agent_args={"api_base":base,"api_key":key,"temperature":a.teacher_temperature,"max_tokens":4096,
                "timeout":180,"extra_body":{"thinking":{"type":"disabled"}}}
    user_args={**agent_args,"temperature":0.0,"max_tokens":1024}
    policy=environment.get_policy()
    if not isinstance(policy,str):raise TypeError("Retail policy 不是文本")
    agent=LLMAgent(tools=environment.get_tools(),domain_policy=policy+AGENT_REMINDER,
                   llm=a.teacher_model,llm_args=agent_args)
    user=UserSimulator(tools=None,instructions=sim,llm=a.user_model,llm_args=user_args)
    orch=Orchestrator(domain="retail",agent=agent,user=user,environment=environment,task=task,
                      max_steps=a.max_steps,max_errors=10,seed=a.seed,validate_communication=True)
    result=orch.run()
    after,ah=runner.snapshot_database(environment)
    if common.file_hash(DB)!=FROZEN_DB_HASH:raise RuntimeError("原始数据库文件发生变化")
    payload={"source_db_file_sha256":FROZEN_DB_HASH,"task_id":c["task_id"],"dataset_split":"train",
             "source_group_id":c["source_group"],"source_kind":c["source_kind"],"model":a.teacher_model,
             "user_model":a.user_model,"timestamp":datetime.now().isoformat(),"initial_db_hash":bh,
             "final_db_hash":ah,"database_changed":bh!=ah,"initial_db_snapshot":before,"final_db_snapshot":after,
             "reference_actions":c["reference_actions"],"state_assertions":c["state_assertions"],
             "simulation_run":runner.to_jsonable(result),
             "teacher_protocol_version":"supplement_v1","user_simulator_protocol_version":"supplement_v1",
             "temperature":a.teacher_temperature,"state_patch":patches}
    dst=NEW/c["task_id"]/f"run_with_snapshots_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
    common.save(dst,payload)
    print("Saved:",dst,flush=True)

def existing(c):
    tid=c["task_id"];paths=[]
    # 独立任务原失败证据已复核，不重复判定；旧变体如有历史轨迹则先复用。
    if c["source_kind"]=="legacy_variant":
        paths += sorted((ROOT/"results/rollouts/generated_records_v2"/tid).glob("run_with_snapshots_*.json"))
    paths += sorted((NEW/tid).glob("run_with_snapshots_*.json"))
    out=[];seen=set()
    for p in paths:
        rh=common.file_hash(p)
        if rh not in seen:out.append((p,rh));seen.add(rh)
    return out

def export(pool,state,counters):
    entries=[];selected=[]
    for c in pool:
        xs=state.get("tasks",{}).get(c["task_id"],{}).get("evaluated_rollouts",[])
        entries.extend(xs)
        good=next((x for x in xs if x["candidate"]),None)
        if good:selected.append(good)
    found={x["task_id"] for x in selected}
    manifest={"version":"CARL-SFT-supplement-v1","target_count":44,"stage1_demo_count":56,
              "target_ids":[c["task_id"] for c in pool],"candidate_count":len(selected),
              "candidate_category_counts":dict(Counter(x["category"] for x in selected)),
              "collection_metrics":dict(counters),"candidates":selected,"all_evaluated_rollouts":entries,
              "missing_task_ids":[c["task_id"] for c in pool if c["task_id"] not in found],
              "approval_status":"pending_review","teacher_protocol":AGENT_REMINDER,
              "user_simulator_protocol":USER_REMINDER,
              "legacy_variant_protocol":VARIANT_USER_PROTOCOL}
    # 为候选和失败一次性导出证据（无完整数据库快照、无 API 密钥）。
    reports=[]
    for x in entries:
        r=common.read(ROOT/x["evaluation_path"])
        reports.append({"entry":x,"report":r})
    common.save(DEST/"sft_supplement_manifest_v1.json",manifest)
    common.save(DEST/"sft_supplement_review_bundle_v1.json",{"manifest":manifest,"evaluations":reports})
    print("补采严格成功候选：",len(selected),"/ 44",manifest["candidate_category_counts"])
    print("新增教师回合/判定请求：",counters["new_rollouts"],counters["new_judge_calls"])
    print("汇总：",DEST.relative_to(ROOT)/"sft_supplement_review_bundle_v1.json",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-api",action="store_true")
    p.add_argument("--max-new-rollouts",type=int,default=0)
    p.add_argument("--max-new-reviews",type=int,default=0)
    p.add_argument("--teacher-model",default="openai/deepseek-flash")
    p.add_argument("--user-model",default="openai/deepseek-flash")
    p.add_argument("--judge-model",default="deepseek-flash")
    p.add_argument("--teacher-temperature",type=float,default=0.2)
    p.add_argument("--max-steps",type=int,default=100)
    p.add_argument("--seed",type=int,default=142)
    p.add_argument("--teacher-task",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.teacher_task:worker(a);return
    pool=get_pool()
    print("固定补采范围：",dict(Counter(c["source_kind"] for c in pool)),flush=True)
    preflight(pool)
    if not a.allow_api:
        print("预检通过；未调用 API。");return
    if not os.environ.get("DEEPSEEK_API_KEY"):raise RuntimeError("缺少 DEEPSEEK_API_KEY")
    if not (0<=a.max_new_rollouts<=44 and 0<=a.max_new_reviews<=88 and a.max_new_rollouts+a.max_new_reviews>0):
        raise ValueError("必须指定有界非零 API 预算")
    state=common.read(STATE) if STATE.exists() else {"version":1,"tasks":{},"judge_attempts":{}}
    counters=Counter({"new_rollouts":0,"new_judge_calls":0})
    try:
        for c in pool:
            tid=c["task_id"]
            st=state["tasks"].setdefault(tid,{"teacher_attempts":0})
            evaluated=[]
            for path,rh in existing(c):
                x=common.process_rollout(path,rh,c,a,counters,state)
                evaluated.append(x)
                if x["candidate"]:break
            st["evaluated_rollouts"]=evaluated
            common.save(STATE,state)
            # 既有失败不强制重复；每个任务补采最多一轮，错误终止后不自动扣费重试。
            has_candidate=any(x["candidate"] for x in evaluated)
            has_unresolved=any(x["reason"]=="语义未决/未获批准" for x in evaluated)
            if not has_candidate and not has_unresolved and st["teacher_attempts"]==0 and counters["new_rollouts"]<a.max_new_rollouts:
                before={h for _,h in existing(c)}
                st["teacher_attempts"]=1
                common.save(STATE,state)
                counters["new_rollouts"]+=1
                print(f"{tid}：补采 {counters['new_rollouts']}/{a.max_new_rollouts}",flush=True)
                common.run([SELF,"--teacher-task",tid,"--allow-api","--teacher-model",a.teacher_model,
                            "--user-model",a.user_model,"--teacher-temperature",str(a.teacher_temperature),
                            "--max-steps",str(a.max_steps),"--seed",str(a.seed)],LOGS/f"{tid}_teacher.log")
                new=[(path,rh) for path,rh in existing(c) if rh not in before]
                if len(new)!=1:raise RuntimeError(f"{tid}：新增回合不唯一")
                evaluated.append(common.process_rollout(*new[0],c,a,counters,state))
                st["evaluated_rollouts"]=evaluated
                common.save(STATE,state)
            good=next((x for x in evaluated if x["candidate"]),None)
            print(tid,c["primary_category"],"候选通过" if good else (evaluated[-1]["reason"] if evaluated else "未采样"),flush=True)
    finally:
        export(pool,state,counters)

if __name__=="__main__":main()
