#!/usr/bin/env python3
"""Windows/CPU 预检，按训练集冻结计划并生成第二次租卡增量上传包。"""
from __future__ import annotations
import argparse,random,sys,subprocess,zipfile
from collections import Counter
from pathlib import Path
from carl_grpo_core_v1 import read,save,sha,adapter_signature,load_capture,verify_alignment

PLAN=Path("docs/experiments/carl_grpo_plan_v1.json")
CONTRACT=Path("docs/evaluation/carl_evaluation_contracts_v1.json")
SFT=Path("results/first_rental/v1/sft_adapter/final")
RESCORE=Path("results/first_rental/v1/rescore_v1_3/rescore_summary_v1_3.json")
PROFILE=Path("results/sft/v1/sft_runtime_profile_v1.json")
DB=Path("_upstream/tau2-bench-verified/data/tau2/domains/retail/db.json")
MODEL_ID="Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION="cdbee75f17c01a7cc42f958dc650907174af0554"
NEW=["scripts/carl_grpo_core_v1.py","scripts/train_carl_grpo_update_v1.py","scripts/run_carl_grpo_v1.py",
     "scripts/prepare_carl_grpo_v1.py","tests/test_carl_grpo_v1.py","docs/experiments/README_CARL_grpo_v1.md"]
SOURCES=["scripts/carl_local_policy_v1.py","scripts/run_carl_local_episode_v1.py","scripts/run_carl_synthetic_dataset_v1.py",
         "scripts/collect_carl_sft_supplement_v1.py","scripts/collect_carl_sft_candidates_v1.py","scripts/carl_trace_v1.py",
         "scripts/evaluate_carl_rollout_v1.py","scripts/carl_reward_v4_core.py","scripts/carl_reporting_facts_v1.py",
         "scripts/judge_carl_semantic_review_v1.py","docs/dataset/dataset_v1_synthetic_task_records_v1.json",
         "docs/dataset/dataset_v1_generated_records_v2.json","docs/dataset/dataset_v1_seed_tasks.json",str(CONTRACT),
         str(PROFILE),"results/sft/v1/sft_train_trajectories_v1.jsonl","results/sft/v1/sft_dataset_manifest_v1.json",str(DB)]
def build_plan(per_category=4):
    result=read(RESCORE)
    if result["version"]!="CARL-evaluator-v1.3" or result["groups"]["grpo_smoke"]["scorable_count"]!=8:
        raise ValueError("V1.3 复评未完成")
    if set(result["groups"])!={"grpo_smoke","base_smoke","base_validation","sft_validation"}:
        raise ValueError("缺完整复评汇总")
    for n,h in result["source_sha256"].items():
        p=Path(n.replace("\\","/"))
        if sha(p)!=h:raise ValueError(f"评估器与复评版本不一致：{p}")
    cs=read(CONTRACT)["records"]
    if Counter(x["split"] for x in cs)!={"train":100,"validation":20,"custom_test":20} or len({x["task_id"] for x in cs})!=140:
        raise ValueError("冻结任务划分不一致")
    train=[x for x in cs if x["split"]=="train"]
    byid={x["task_id"]:x for x in train}
    pilot=["CARL-RET-0200","CARL-RET-0259"]
    for t in pilot:
        if t not in byid:raise ValueError("pilot task not in training split")
    traj=Path("results/sft/v1/sft_train_trajectories_v1.jsonl")
    from json import loads
    seen={loads(line)["task_id"] for line in traj.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    if len(seen)!=83 or not seen<=byid.keys() or sha(traj)!=read("results/sft/v1/sft_dataset_manifest_v1.json")["trajectory_sha256"]:
        raise ValueError("冻结 SFT 集不一致")
    if sha(DB)!="dbde692e380bb4ad17f9f7841172cf1e69bebad2daa405628ccdc52a42b3b9b0":raise ValueError("DB hash mismatch")
    rng=random.Random(42);selected={};used_groups={byid[t]["source_group"] for t in pilot}
    # 先为各类别分配可用的未见任务，再随机补齐；任务源组不重复，不按验证结果选择。
    pools={}
    for cat in ("C1","C2","C3","C4","C5","C6"):
        pool=sorted((c for c in train if c["primary_category"]==cat and c["task_id"] not in pilot),key=lambda x:x["task_id"])
        rng.shuffle(pool);pools[cat]=pool;selected[cat]=[]
    # 优先保证来源容量较少类别；每类至少一个未见（若有可用来源组）。
    cats=sorted(pools,key=lambda c:len({x["source_group"] for x in pools[c]}))
    for cat in cats:
        pick=next((x for x in pools[cat] if x["task_id"] not in seen and x["source_group"] not in used_groups),None)
        if pick:selected[cat].append(pick);used_groups.add(pick["source_group"])
    for cat in cats:
        for x in pools[cat]:
            if len(selected[cat])>=per_category:break
            if x["source_group"] in used_groups:continue
            selected[cat].append(x);used_groups.add(x["source_group"])
        if len(selected[cat])!=per_category:raise ValueError(f"{cat} 不能在不重复来源组的前提下满足配额")
    ordered=[selected[cat][i] for i in range(per_category) for cat in sorted(selected)]
    roster=[{"task_id":x["task_id"],"category":x["primary_category"],"source_group":x["source_group"],"sft_seen":x["task_id"] in seen} for x in ordered]
    hashes={Path(f).as_posix():sha(f) for f in NEW+SOURCES}
    return {"version":"CARL-GRPO-plan-v1","model_id":MODEL_ID,"model_revision":MODEL_REVISION,"reference_signature":adapter_signature(SFT),
            "evaluation_version":result["version"],"rescore_sha256":sha(RESCORE),"source_sha256":hashes,
            "group_size":4,"tasks_per_round":2,"tasks_per_category":per_category,"formal_roster":roster,
            "pilot_tasks":pilot,"seed":20261219,"ppo_epochs":2,"lr":5e-6,"clip":.2,"beta":.02,"max_context":16384,
            "max_new_tokens":1024,"max_steps":100,"temperature":1.0,"ref":"frozen SFT","optim":"AdamW weight_decay=0",
            "C_reward":"binary outcome success; no constraint bonus or safety penalty",
            "D_reward":"frozen CARL V4; confirmed critical=-1",
            "admission":"train; intact group of four; real aligned assistant tokens; both numeric rewards known; negative allowed; unscorable group skipped",
            "formal_approval_required":True,"no_test_data_used":True}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tasks-per-category",type=int,default=4,choices=(2,3,4))
    a=p.parse_args()
    subprocess.run([sys.executable,"-X","utf8","tests/test_carl_grpo_v1.py"],check=True)
    plan=build_plan(a.tasks_per_category)
    # 昨日真实数据的新增检查：环境接收消息与采样原始 token 证据对齐。
    # 原始轨迹只用于验证 I/O 合约，不在 pilot 或正式训练复用。
    captures=sorted(Path("results/first_rental/v1/grpo_smoke").glob("*/trial_*/policy_capture.jsonl"))
    if len(captures)!=8:raise ValueError("缺少八条真实采样证据")
    for cap in captures:
        try:
            verify_alignment(load_capture(cap,plan["max_context"],plan["max_new_tokens"]),read(cap.parent/"rollout.json"))
        except (ValueError,KeyError,TypeError) as exc:
            raise ValueError(f"旧轨迹真实消息对齐检查失败：{cap}: {exc}") from exc
    print("8/8 existing real capture-to-environment alignment passed; no resampling.")
    if PLAN.exists() and read(PLAN)!=plan:raise ValueError("计划已冻结且内容不同；停止覆盖")
    save(PLAN,plan)
    output=a.output
    if output.exists():raise FileExistsError(output)
    include=NEW+[str(PLAN),str(RESCORE),"scripts/evaluate_carl_rollout_v1.py","scripts/carl_reporting_facts_v1.py","scripts/judge_carl_semantic_review_v1.py"]
    # 既有实例的其余代码和数据已验证过；云端 preflight 逐文件验证哈希，不复制大模型、DB、密钥或旧实验。
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in include:z.write(f,Path(f).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():raise RuntimeError("ZIP checksum failure")
    tmp.replace(output)
    print("Pilot: 2 tasks x 4 fresh rollouts, D only")
    print("Formal roster:",len(plan["formal_roster"]),dict(Counter(x["category"] for x in plan["formal_roster"])))
    print("SFT seen/unseen:",dict(Counter("seen" if x["sft_seen"] else "unseen" for x in plan["formal_roster"])))
    print("Upload package:",output,"bytes:",output.stat().st_size,flush=True)
    print("No model API, no GPU, no test tasks evaluated.")
if __name__=="__main__":main()
