#!/usr/bin/env python3
"""一次连续运行 7 x (20 自建留出 + 40 官方 Retail test)，安全任务边界暂停；不更新权重。"""
from __future__ import annotations
import argparse,contextlib,fcntl,math,os,shutil,sys,traceback
from pathlib import Path
from datetime import datetime
from collections import Counter
from statistics import mean
from carl_grpo_core_v1 import read,save,sha,verify_alignment
from carl_final_evaluation_core_v1 import paired,summarize
import run_carl_final_evaluation_v1 as custom
import run_carl_official_test_episode_v1 as official

OUT=custom.OUT;LOG=custom.LOG
PLAN=Path("docs/experiments/carl_final_suite_plan_v1.json")
CONTROL=OUT/"PAUSE_REQUESTED"
PAIRS=[("A_base","B_sft"),("B_sft","C_seed1"),("B_sft","D_seed1"),("B_sft","C_seed2"),("B_sft","D_seed2"),
       ("C_seed1","D_seed1"),("C_seed2","D_seed2"),("C_seed1","E_seed1"),("E_seed1","D_seed1")]

class PauseRequested(Exception):pass
def pause_boundary():
    if CONTROL.exists():raise PauseRequested("pause requested at a safe episode boundary")

def load_plan():
    p=custom.load_plan();ext=read(PLAN)
    if ext["version"]!="CARL-final-suite-v1" or sha(custom.PLAN)!=ext["custom_plan_sha256"] or ext["total_attempts"]!=420:
        raise ValueError("suite plan drift")
    if ext["model_order"]!=p["model_order"] or ext["official_task_ids"]!=p["official_retail_test_ids"]:
        raise ValueError("suite roster mismatch")
    for f,h in ext["source_sha256"].items():
        if sha(f)!=h:raise ValueError("suite source drift: "+f)
    return p,ext

def preflight(model,p,ext):
    launch=custom.preflight(model,p)
    native=official.preflight()
    source_ids=set()
    for r in read(custom.grpo.CONTRACT)["records"]:
        if r["source_group"].startswith("tasks_"):
            source_ids.update(r["source_group"].split("_")[1:])
    if source_ids.intersection(native["official_task_ids"]):
        raise ValueError("official test/source group overlap")
    if shutil.disk_usage(OUT).free<3*2**30:raise RuntimeError("Need >=3 GiB free for combined evaluation")
    combined={"version":ext["version"],"suite_plan_sha256":sha(PLAN),"custom_launch_sha256":sha(OUT/"frozen_launch_plan.json"),
              "model":launch["model"],"models":launch["models"],"custom_tasks":launch["tasks"],**native}
    file=OUT/"frozen_suite_launch.json"
    if file.exists() and read(file)!=combined:raise ValueError("suite launch drift; do not mix experiments")
    if not file.exists():save(file,combined)
    print("COMBINED PREFLIGHT PASSED: 140 custom + 280 official = 420; no API or training",flush=True)
    return combined

def official_identity(spec,tid,p):
    return {"model_group":spec["name"],"adapter_signature":spec["signature"],"task_id":tid,"trial":1,"seed":p["seed"],
            "split":"official_test","temperature":p["temperature"],"plan_sha256":sha(PLAN)}

def official_sample(policy,d,logs,tid,p,identity,retry):
    cap=d/"policy_capture.jsonl";roll=d/"rollout.json";start=d/"episode_started.json";status=d/"sampling_complete.json"
    if status.is_file():
        st=read(status)
        if read(start)["identity"]!=identity or sha(cap)!=st["capture_sha256"] or (st.get("rollout_sha256") is not None and sha(roll)!=st["rollout_sha256"]):
            raise ValueError("official sampling evidence changed")
        if st["status"] in ("complete","context_budget_exhausted"):return st
        if not retry:raise RuntimeError("previous infrastructure failure; inspect before --retry-interrupted")
    if d.exists() and any(d.iterdir()):
        if not retry:raise RuntimeError(f"interrupted episode {d}; explicitly inspect before --retry-interrupted")
        dst=d.parent/"interrupted"/(d.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(d),str(dst))
    if policy is None:raise RuntimeError("sampling missing live policy")
    d.mkdir(parents=True,exist_ok=True);pos=policy.capture.stat().st_size
    save(start,{"identity":identity,"capture_source":str(policy.capture),"capture_byte_start":pos})
    rc=custom.grpo.run_logged(["scripts/run_carl_official_test_episode_v1.py","--phase","rollout","--task-id",tid,
                             "--output",roll,"--port",policy.port,"--allow-api","--approve-test"],
                              logs/f"{tid}_rollout.log",use_api=True)
    with policy.capture.open("rb") as f:f.seek(pos);cap.write_bytes(f.read())
    rows=custom.capture_rows(cap)
    errors=[x["server_error"] for x in rows if "server_error" in x]
    complete=rc==0 and roll.is_file() and bool(rows) and not errors
    result="complete" if complete else "context_budget_exhausted" if not roll.exists() and custom.budget_only(rows,p["max_context"],rc) else "infrastructure_failure"
    st={"status":result,"exit_code":rc,"errors":errors,"capture_sha256":sha(cap),"rollout_sha256":sha(roll) if roll.exists() else None}
    save(status,st)
    if result=="infrastructure_failure":raise RuntimeError(f"infrastructure failure; preserved: {d}")
    return st

def official_episode(d,logs,tid,identity,st,p):
    cap=d/"policy_capture.jsonl";rows=custom.capture_rows(cap)
    base={**identity,**custom.stats(rows),"capture_path":str(cap),"capture_sha256":st["capture_sha256"],
          "training_approved":False,"evaluator":"tau2 native ALL"}
    if st["status"]=="context_budget_exhausted":
        return {**base,"termination_reason":"context_budget_exhausted","episode_integrity":"incomplete",
                "official_reward":None,"official_success":False,"native_score_available":False}
    roll=d/"rollout.json";payload=read(roll);rh=st["rollout_sha256"]
    if payload["task_id"]!=tid or payload["dataset_split"]!="official_test" or payload["seed"]!=42 or payload["temperature"]!=0:
        raise ValueError("official rollout identity mismatch")
    term=payload["simulation_run"].get("termination_reason")
    base.update(rollout_path=str(roll),rollout_sha256=rh,termination_reason=term)
    if any("server_error" in x or x.get("sample") is not False for x in rows):raise ValueError("not frozen greedy capture")
    try:verify_alignment(rows,payload)
    except (ValueError,TypeError,KeyError) as e:
        return {**base,"episode_integrity":"unverified","alignment_error":str(e),"official_reward":None,"official_success":None,"native_score_available":False}
    ev=d/"official_evaluation.json"
    if not ev.exists():
        rc=custom.grpo.run_logged(["scripts/run_carl_official_test_episode_v1.py","--phase","score","--task-id",tid,
                                  "--rollout",roll,"--output",ev,"--approve-test"],logs/f"{tid}_native_eval.log")
        if rc:raise RuntimeError(f"native scoring failed: {d}; rollout preserved; resume scoring without resampling")
    e=read(ev);r=e["reward"]
    if e["rollout_sha256"]!=rh or e["task_id"]!=tid or e["evaluation_type"]!="all" or type(r) not in (int,float) or not math.isfinite(r) or not 0<=r<=1:
        raise ValueError("native evaluation receipt mismatch")
    return {**base,"episode_integrity":"pass","official_reward":r,"official_success":r==1.,
            "native_score_available":True,"evaluation_path":str(ev),"evaluation_sha256":sha(ev)}

def official_stats(rows,expected):
    n=len(rows)
    if n>expected or len({(r["task_id"],r["trial"]) for r in rows})!=n:raise ValueError("duplicate official results")
    known=[x["official_reward"] for x in rows if x["native_score_available"]]
    cnt={k:sum(x["official_success"] is v for x in rows) for k,v in [("pass",True),("fail",False),("unknown",None)]}
    budget=sum(x["termination_reason"]=="context_budget_exhausted" for x in rows)
    return {"expected":expected,"recorded":n,"attempts_complete":n==expected,"official_success_counts":cnt,
            "full_roster_success_rate":cnt["pass"]/expected,"full_roster_success_upper_bound":(cnt["pass"]+cnt["unknown"]+expected-n)/expected,
            "native_score_available":len(known),"native_mean_reward_scorable_only":mean(known) if known else None,
            "native_full_roster_reward_lower_bound":sum(known)/expected,
            "native_full_roster_reward_upper_bound":(sum(known)+expected-len(known)-budget)/expected,
            "context_exhausted":budget,"integrity":dict(Counter(x["episode_integrity"] for x in rows)),"rows":rows}

def progress(state,detail=None):
    counts={}
    for split,n in [("custom_test",20),("official_test",40)]:
        counts[split]={name:len(list((OUT/split/name/"episodes").glob("*/trial_1/episode_summary.json"))) for name in custom.MODEL_NAMES}
    s={"status":state,"time":datetime.now().isoformat(),"planned":420,"recorded":sum(sum(x.values()) for x in counts.values()),"counts":counts}
    if detail:s["detail"]=detail
    save(OUT/"suite_status.json",s)
    return s

def run_split(a,p,launch,split):
    is_custom=split=="custom_test"
    ids=launch["custom_tasks" if is_custom else "official_task_ids"];expected=len(ids)
    identity_fn=custom.receipt if is_custom else official_identity
    sample_fn=custom.sample if is_custom else official_sample
    summarize_fn=custom.summarize_episode if is_custom else official_episode
    stats_fn=summarize if is_custom else official_stats
    scores={}
    for spec in launch["models"]:
        pause_boundary()
        name=spec["name"];d=OUT/split/name;logs=LOG/split/name
        if d.exists() and any(d.iterdir()) and not a.resume:raise RuntimeError("Existing results; use --resume")
        print("MODEL START",split,name,flush=True)
        pending=[d/"episodes"/tid/"trial_1" for tid in ids if not (d/"episodes"/tid/"trial_1/episode_summary.json").is_file()]
        need_service=any(not (ep/"sampling_complete.json").is_file() or read(ep/"sampling_complete.json")["status"]=="infrastructure_failure" for ep in pending)
        mgr=custom.Policy(launch["model"],spec,p,d,logs) if need_service else contextlib.nullcontext(None)
        rows=[]
        with mgr as policy:
            for tid in ids:
                pause_boundary()
                identity=identity_fn(spec,tid,p);ep=d/"episodes"/tid/"trial_1"
                if (ep/"episode_summary.json").exists():s=custom.validate_cached(ep,identity)
                else:
                    st=sample_fn(policy,ep,logs,tid,p,identity,a.retry_interrupted)
                    s=summarize_fn(ep,logs,tid,identity,st,p)
                    save(ep/"episode_summary.json",s)
                rows.append(s)
                save(d/"summary.json",stats_fn(rows,expected))
                state=progress("running")
                print("FINAL TEST",split,name,len(rows),"/",expected,tid,
                      "success",s["strict_success" if is_custom else "official_success"],
                      "TOTAL",state["recorded"],"/420",flush=True)
                pause_boundary()
        scores[name]=stats_fn(rows,expected)
        print("MODEL COMPLETE",split,name,len(rows),flush=True)
    keys=("outcome_success","strict_success","business_success") if is_custom else ("official_success",)
    result={"version":p["version"] if is_custom else "CARL-final-suite-v1","plan_sha256":sha(custom.PLAN if is_custom else PLAN),
            "split":split,"total_attempts":sum(x["recorded"] for x in scores.values()),"models":scores,
            "paired":{x+"_vs_"+y:{k:paired(scores[x]["rows"],scores[y]["rows"],k) for k in keys} for x,y in PAIRS}}
    if result["total_attempts"]!=7*expected:raise ValueError("incomplete split")
    save(OUT/(split+"_summary.json"),result)
    print("SPLIT COMPLETE",split,result["total_attempts"],flush=True)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True);ap.add_argument("--stage",choices=["preflight","all"],default="preflight")
    ap.add_argument("--allow-api",action="store_true");ap.add_argument("--approve-test",action="store_true")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--retry-interrupted",action="store_true")
    a=ap.parse_args()
    if a.retry_interrupted and not a.resume:raise ValueError("--retry-interrupted requires --resume")
    p,ext=load_plan()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"custom_test.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=="preflight":
            preflight(a.model,p,ext);return
        if not (a.allow_api and a.approve_test and os.getenv("DEEPSEEK_API_KEY","").strip()):raise PermissionError("explicit holdout and API approval required")
        try:
            pause_boundary()
            launch=preflight(a.model,p,ext)
            progress("running")
            c=run_split(a,p,launch,"custom_test")
            o=run_split(a,p,launch,"official_test")
            if c["total_attempts"]+o["total_attempts"]!=420:raise ValueError("not all 420 recorded")
            save(OUT/"all_tests_summary.json",{"version":ext["version"],"total_attempts":420,"training_performed":False,
                 "custom_test":{"attempts":140,"summary":str(OUT/"custom_test_summary.json"),"sha256":sha(OUT/"custom_test_summary.json")},
                 "official_test":{"attempts":280,"summary":str(OUT/"official_test_summary.json"),"sha256":sha(OUT/"official_test_summary.json")},
                 "frozen_suite_launch_sha256":sha(OUT/"frozen_suite_launch.json")})
            progress("complete")
            print("FINAL SUITE ALL COMPLETE: 420 recorded attempts; no training",flush=True)
        except PauseRequested:
            progress("paused")
            print("PAUSED SAFELY: all finished episodes preserved; policy service closed",flush=True)
        except BaseException as e:
            progress("interrupted",str(e))
            raise
if __name__=="__main__":main()
