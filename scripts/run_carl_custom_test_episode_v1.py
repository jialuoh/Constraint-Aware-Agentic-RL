#!/usr/bin/env python3
"""最终评估专用入口：只允许明确批准的 custom_test；原 train/validation runner 不改。"""
import argparse,copy,json,os,sys
from pathlib import Path
from datetime import datetime
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/"scripts"))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task-id",required=True);p.add_argument("--split",choices=["custom_test"],required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--port",type=int,default=8765)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--temperature",type=float,choices=[0.,1.],default=0.)
    p.add_argument("--max-steps",type=int,default=100);p.add_argument("--allow-api",action="store_true");p.add_argument("--allow-custom-test",action="store_true");a=p.parse_args()
    if not a.allow_custom_test or a.temperature!=0.:raise PermissionError("final test requires explicit approval and frozen greedy decode")
    if not a.allow_api or not os.environ.get("DEEPSEEK_API_KEY"):raise RuntimeError("缺少 --allow-api 或 DEEPSEEK_API_KEY")
    if a.output.exists():raise FileExistsError(a.output)
    import run_carl_synthetic_dataset_v1 as runner
    from carl_trace_v1 import source_snapshot,FROZEN_DB_HASH
    from evaluate_carl_rollout_v1 import load_contract,load_source_record,DEFAULT_CONTRACTS,DEFAULT_DATASET
    # 复用补采的冻结 user protocol，不复用教师 agent reminder。
    from collect_carl_sft_supplement_v1 import build_episode,LEGACY_SEEDS,DB
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.environment import get_environment
    from tau2.agent.llm_agent import LLMAgent
    from tau2.user.user_simulator import UserSimulator
    from tau2.orchestrator.orchestrator import Orchestrator
    c=load_contract(DEFAULT_CONTRACTS,a.task_id)
    if c["split"]!=a.split:raise ValueError("split mismatch")
    record=load_source_record(c,DEFAULT_DATASET)
    seeds={str(r["task_id"]):r for r in runner.read_json(LEGACY_SEEDS)["records"]}
    task,sim=build_episode(c,record,seeds,runner)
    patches=record.get("environment",{}).get("state_patch",[])
    frozen=source_snapshot(DB,patches)
    env=get_environment(RetailDB.model_validate(copy.deepcopy(frozen)))
    before,bh=runner.snapshot_database(env)
    if before!=frozen:raise ValueError("initial state mismatch")
    key=os.environ["DEEPSEEK_API_KEY"]
    base=os.environ.get("DEEPSEEK_API_BASE","https://api.deepseek.com")
    agent=LLMAgent(tools=env.get_tools(),domain_policy=env.get_policy(),llm="openai/carl-local",
        llm_args={"api_base":f"http://127.0.0.1:{a.port}/v1","api_key":"carl-local-only",
                  "temperature":a.temperature,"seed":a.seed,"max_tokens":1024,"timeout":240,"num_retries":0})
    user=UserSimulator(tools=None,instructions=sim,llm="openai/deepseek-flash",
        llm_args={"api_base":base,"api_key":key,"temperature":0.,"max_tokens":1024,"timeout":180,
                  "extra_body":{"thinking":{"type":"disabled"}}})
    result=Orchestrator(domain="retail",agent=agent,user=user,environment=env,task=task,
         max_steps=a.max_steps,max_errors=10,seed=a.seed,validate_communication=True).run()
    after,ah=runner.snapshot_database(env)
    source_snapshot(DB,patches)  # 校验源 DB 未被修改
    payload={"source_db_file_sha256":FROZEN_DB_HASH,"task_id":c["task_id"],"dataset_split":a.split,
             "source_group_id":c["source_group"],"source_kind":c["source_kind"],"model":"Qwen3-4B-Instruct-2507-local",
             "user_model":"openai/deepseek-flash","user_simulator_protocol_version":"supplement_v1",
             "timestamp":datetime.now().isoformat(),"initial_db_hash":bh,"final_db_hash":ah,"database_changed":bh!=ah,
             "initial_db_snapshot":before,"final_db_snapshot":after,"reference_actions":c["reference_actions"],
             "state_assertions":c["state_assertions"],"simulation_run":runner.to_jsonable(result),"temperature":a.temperature,
             "seed":a.seed,"state_patch":patches}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8");tmp.replace(a.output)
    print("SAVED",a.output,flush=True)
if __name__=="__main__":main()
