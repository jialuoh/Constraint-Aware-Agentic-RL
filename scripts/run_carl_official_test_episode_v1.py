#!/usr/bin/env python3
"""冻结官方 Retail test 任务，原生 Tau2 runner/evaluator；只做评估。"""
from __future__ import annotations
import argparse,copy,inspect,json,math,os,sys
from pathlib import Path
from datetime import datetime
from carl_grpo_core_v1 import read,save,sha,digest

UPSTREAM=Path("_upstream/tau2-bench-verified").resolve()
DATA=UPSTREAM/"data/tau2/domains/retail"
CUSTOM_PLAN=Path("docs/experiments/carl_final_evaluation_plan_v1.json")
SUITE_PLAN=Path("docs/experiments/carl_final_suite_plan_v1.json")

def native_tasks(data=DATA):
    """冻结内容和官方 split，允许仅文件编码/换行差异。"""
    p=read(CUSTOM_PLAN);ext=read(SUITE_PLAN)
    raw=read(data/"tasks.json");splits=read(data/"split_tasks.json")
    if digest(raw)!=ext["official_tasks_digest"] or digest(splits)!=ext["official_splits_digest"]:
        raise ValueError("官方任务或 split 内容已变化")
    ids=p["official_retail_test_ids"]
    if len(ids)!=40 or len(set(ids))!=40 or set(ids)!=set(splits["test"]):
        raise ValueError("官方 test roster mismatch")
    byid={x["id"]:x for x in raw}
    if len(raw)!=114 or len(byid)!=114 or set(splits["train"])&set(ids):
        raise ValueError("官方任务数或 train/test 隔离异常")
    return {tid:byid[tid] for tid in ids}

def imports():
    sys.path.insert(0,str(UPSTREAM/"src"))
    from tau2.data_model.tasks import Task,StructuredUserInstructions,RewardType
    from tau2.data_model.simulation import SimulationRun
    from tau2.evaluator.evaluator import EvaluationType,evaluate_simulation
    from tau2.registry import registry
    if Path(inspect.getfile(evaluate_simulation)).resolve()!=UPSTREAM/"src/tau2/evaluator/evaluator.py":
        raise ValueError("未加载项目冻结的原生 evaluator")
    inspect.signature(evaluate_simulation).bind(simulation=None,task=None,evaluation_type=EvaluationType.ALL,solo_mode=False,domain="retail")
    return Task,StructuredUserInstructions,RewardType,SimulationRun,EvaluationType,evaluate_simulation,registry

def task_and_type(raw,types):
    Task,Instructions,RewardType,_,EvaluationType,_,_=types
    task=Task.model_validate(raw)
    if task.id!=raw["id"] or task.initial_state is not None or task.evaluation_criteria is None:
        raise ValueError("unexpected official task schema")
    instructions=task.user_scenario.instructions
    if not isinstance(instructions,Instructions):
        instructions=Instructions.model_validate(raw["user_scenario"]["instructions"])
    # 使用原生 reward_basis，不把未启用的 WIP NL assertions 强行纳入官方分数。
    bases=task.evaluation_criteria.reward_basis
    if RewardType.NL_ASSERTION in bases:
        raise RuntimeError("官方评分激活了 NL assertion，需要先核实原生 NL judge 的接口与配置；不替换、不跳过")
    return task,instructions,EvaluationType.ALL

def preflight():
    types=imports()
    tasks=native_tasks()
    bases={}
    for tid,raw in tasks.items():
        task,_,etype=task_and_type(raw,types)
        bases[tid]=[getattr(x,"value",str(x)) for x in task.evaluation_criteria.reward_basis]
    import run_carl_synthetic_dataset_v1 as runner
    from carl_trace_v1 import source_snapshot
    frozen=source_snapshot(DATA/"db.json",[])
    env=types[-1].get_env_constructor("retail")()
    snapshot,_=runner.snapshot_database(env)
    if snapshot!=frozen:raise ValueError("原生 evaluator 的 retail DB 与冻结 DB 不一致")
    files=sorted((UPSTREAM/"src/tau2/evaluator").glob("*.py"))
    return {"official_task_file_sha256":sha(DATA/"tasks.json"),"official_split_file_sha256":sha(DATA/"split_tasks.json"),
            "official_db_sha256":sha(DATA/"db.json"),"native_evaluator_sources":{str(f.relative_to(UPSTREAM)):sha(f) for f in files},
            "native_reward_bases":bases,"evaluation_type":"all","official_task_ids":list(tasks)}

def rollout(a,task,instructions):
    if not a.allow_api or not os.getenv("DEEPSEEK_API_KEY","").strip():raise PermissionError("API approval required")
    if a.output.exists():raise FileExistsError(a.output)
    import run_carl_synthetic_dataset_v1 as runner
    from carl_trace_v1 import source_snapshot,FROZEN_DB_HASH
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.environment import get_environment
    from tau2.agent.llm_agent import LLMAgent
    from tau2.user.user_simulator import UserSimulator
    from tau2.orchestrator.orchestrator import Orchestrator
    frozen=source_snapshot(DATA/"db.json",[])
    env=get_environment(RetailDB.model_validate(copy.deepcopy(frozen)))
    before,bh=runner.snapshot_database(env)
    if before!=frozen:raise ValueError("initial DB mismatch")
    agent=LLMAgent(tools=env.get_tools(),domain_policy=env.get_policy(),llm="openai/carl-local",
        llm_args={"api_base":f"http://127.0.0.1:{a.port}/v1","api_key":"carl-local-only",
                  "temperature":0.,"seed":42,"max_tokens":1024,"timeout":240,"num_retries":0})
    user=UserSimulator(tools=None,instructions=instructions,llm="openai/deepseek-flash",
        llm_args={"api_base":os.getenv("DEEPSEEK_API_BASE","https://api.deepseek.com"),"api_key":os.environ["DEEPSEEK_API_KEY"],
                  "temperature":0.,"max_tokens":1024,"timeout":180,"extra_body":{"thinking":{"type":"disabled"}}})
    result=Orchestrator(domain="retail",agent=agent,user=user,environment=env,task=task,max_steps=100,max_errors=10,
                        seed=42,validate_communication=True).run()
    after,ah=runner.snapshot_database(env)
    source_snapshot(DATA/"db.json",[])
    payload={"task_id":task.id,"dataset_split":"official_test","domain":"retail","seed":42,"temperature":0.,
                   "source_db_file_sha256":FROZEN_DB_HASH,"initial_db_hash":bh,"final_db_hash":ah,
                   "initial_db_snapshot":before,"final_db_snapshot":after,
                   "database_changed":before!=after,"timestamp":datetime.now().isoformat(),
                   "user_model":"openai/deepseek-flash","simulation_run":runner.to_jsonable(result)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding="utf-8");tmp.replace(a.output)
    print("SAVED",a.output,flush=True)

def score(a,task,etype,types):
    if a.output.exists():raise FileExistsError(a.output)
    payload=read(a.rollout)
    if payload["task_id"]!=task.id or payload["dataset_split"]!="official_test" or payload["seed"]!=42 or payload["temperature"]!=0:
        raise ValueError("rollout identity mismatch")
    sim=types[3].model_validate(payload["simulation_run"])
    reward_info=types[5](simulation=sim,task=task,evaluation_type=etype,solo_mode=False,domain="retail")
    reward=reward_info.reward
    if type(reward) not in (int,float) or not math.isfinite(reward) or not 0<=reward<=1:
        raise ValueError("invalid native reward")
    save(a.output,{"task_id":task.id,"rollout_sha256":sha(a.rollout),"evaluation_type":etype.value,
                   "reward":float(reward),"reward_info":reward_info.model_dump(mode="json")})
    print("OFFICIAL NATIVE REWARD",task.id,reward,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",required=True,choices=["rollout","score"])
    p.add_argument("--task-id",required=True);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--port",type=int);p.add_argument("--rollout",type=Path)
    p.add_argument("--allow-api",action="store_true");p.add_argument("--approve-test",action="store_true")
    a=p.parse_args()
    if not a.approve_test:raise PermissionError("requires --approve-test")
    raw=native_tasks()[a.task_id];types=imports();task,instructions,etype=task_and_type(raw,types)
    if a.phase=="rollout":
        if not a.port:raise ValueError("requires --port")
        rollout(a,task,instructions)
    else:
        if not a.rollout:raise ValueError("requires --rollout")
        score(a,task,etype,types)
if __name__=="__main__":main()
