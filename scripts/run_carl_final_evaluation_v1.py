#!/usr/bin/env python3
"""最终自建留出测试：固定七模型/20任务/同一 greedy 协议；不训练、不改源数据。"""
from __future__ import annotations
import argparse,contextlib,json,os,re,shutil,socket,subprocess,sys,time,urllib.request
from pathlib import Path
from datetime import datetime
from collections import Counter
from carl_grpo_core_v1 import read,save,sha,adapter_signature,verify_alignment
from carl_final_evaluation_core_v1 import check_status,summarize,paired
import run_carl_grpo_v1 as grpo
import run_carl_third_rental_v1 as third

OUT=Path("results/final_evaluation/v1")
LOG=Path("logs/final_evaluation/v1")
PLAN=Path("docs/experiments/carl_final_evaluation_plan_v1.json")
ROOT=Path.cwd()
MODEL_NAMES=("A_base","B_sft","C_seed1","D_seed1","C_seed2","D_seed2","E_seed1")
RUN_NAMES=("formal_C","formal_D","formal_C_seed2","formal_D_seed2","formal_E_seed1")
def load_plan():
    p=read(PLAN)
    if p["version"]!="CARL-final-evaluation-plan-v1" or p["parent_plan_sha256"]!=sha(grpo.PLAN):raise ValueError("frozen plan mismatch")
    for k,v in p["new_source_sha256"].items():
        if sha(k)!=v:raise ValueError("new source hash mismatch: "+k)
    if p["model_order"]!=list(MODEL_NAMES) or p["custom_tasks"]!=[f"CARL-RET-{i:04d}" for i in range(282,302)]:
        raise ValueError("fixed test roster mismatch")
    if (p["seed"],p["temperature"],p["trials"],p["max_context"],p["max_new_tokens"],p["max_steps"])!=(42,0,1,16384,1024,100):raise ValueError("inference plan mismatch")
    return p

def model_receipts(gp,ext):
    third.historical_receipts(ext,True)
    suite=read(third.OUT/"third_rental/suite_summary.json")
    if not suite["completed"] or suite["total_attempted_episodes"]!=288 or [x["run"] for x in suite["runs"]]!=list(third.SUCCESS):raise ValueError("third rental incomplete")
    if suite["extension_plan_sha256"]!=sha(third.PLAN):raise ValueError("third rental plan mismatch")
    byrun={x["run"]:x for x in suite["runs"]}
    models=[{"name":"A_base","adapter":None,"signature":None},
            {"name":"B_sft","adapter":str(grpo.SFT.resolve()),"signature":gp["reference_signature"]}]
    if adapter_signature(grpo.SFT)!=gp["reference_signature"]:raise ValueError("SFT mismatch")
    for name,r in zip(MODEL_NAMES[2:],RUN_NAMES):
        root=third.OUT/r;p=root/"run_summary.json";s=read(p)
        if not s["completed"] or not s["actor_updated"] or s["attempted_episodes"]!=96 or len(s["rounds"])!=12 or s["plan_sha256"]!=sha(grpo.PLAN):
            raise ValueError("incomplete run "+r)
        if r in byrun and (sha(p)!=byrun[r]["summary_sha256"] or s["final_adapter_signature"]!=byrun[r]["final_adapter_signature"]):raise ValueError("third summary drift")
        adapter=Path(s["final_actor"]).resolve()
        if not adapter.is_relative_to(root.resolve()) or adapter_signature(adapter)!=s["final_adapter_signature"]:raise ValueError("final actor mismatch")
        models.append({"name":name,"adapter":str(adapter),"signature":s["final_adapter_signature"],"source_run":r,"source_run_sha256":sha(p)})
    return models

def preflight(model,p):
    gp=grpo.preflight(model);orig,ext=third.load_plan()
    if gp!=orig:raise ValueError("frozen training plan mismatch")
    contracts=read(grpo.CONTRACT)["records"]
    if Counter(x["split"] for x in contracts)!={"train":100,"validation":20,"custom_test":20}:raise ValueError("split mismatch")
    ids=sorted(x["task_id"] for x in contracts if x["split"]=="custom_test")
    if ids!=p["custom_tasks"]:raise ValueError("test roster mismatch")
    held={x["source_group"] for x in contracts if x["split"]=="custom_test"}
    if len(held)!=20 or held.intersection(x["source_group"] for x in contracts if x["split"]!="custom_test"):raise ValueError("source leakage")
    if os.environ.get("HF_HUB_OFFLINE")!="1" or os.environ.get("TRANSFORMERS_OFFLINE")!="1" or os.getenv("DEEPSEEK_API_BASE","https://api.deepseek.com").rstrip("/")!="https://api.deepseek.com":raise ValueError("environment mismatch")
    models=model_receipts(gp,ext)
    # Static held-out schema and DB validation only; no samples, answers, API, policy parameter updates.
    from collect_carl_sft_supplement_v1 import preflight as validate
    validate([x for x in contracts if x["split"]=="custom_test"])
    print("FINAL MODELS VERIFIED", [x["name"] for x in models],flush=True)
    subprocess.run([sys.executable,"-c","import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0)); f,t=torch.cuda.mem_get_info(); print('GPU free GiB', f/2**30); assert f>=22*2**30"],check=True,
                   env={k:v for k,v in os.environ.items() if k!="DEEPSEEK_API_KEY"})
    OUT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(OUT).free<2*2**30:raise RuntimeError("Need >=2 GiB free for custom test evidence")
    launch={"version":p["version"],"plan_sha256":sha(PLAN),"parent_plan_sha256":sha(grpo.PLAN),
            "model":str(Path(model).resolve()),"models":models,"tasks":ids,"seed":p["seed"],
            "temperature":p["temperature"],"trials":p["trials"],"max_context":p["max_context"]}
    f=OUT/"frozen_launch_plan.json"
    if f.exists() and read(f)!=launch:raise ValueError("final evaluation launch drift")
    if not f.exists():save(f,launch)
    print("FINAL EVALUATION PREFLIGHT PASSED: 7 x 20 = 140; no API or training",flush=True)
    return launch

class Policy:
    """Same locked HF service as GRPO, support Base without adapter."""
    def __init__(self,model,spec,p,d,logs):
        self.model,self.spec,self.p,self.d,self.logs=model,spec,p,d,logs
        self.proc=None;self.log=None
    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));self.port=sock.getsockname()[1]
        self.d.mkdir(parents=True,exist_ok=True);self.logs.mkdir(parents=True,exist_ok=True)
        self.capture=self.d/"captures"/f"service_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
        self.capture.parent.mkdir(parents=True,exist_ok=True);self.capture.touch(exist_ok=False)
        self.log=(self.logs/"policy_service.log").open("a",encoding="utf-8")
        cmd=[sys.executable,"-u","scripts/carl_local_policy_v1.py","--model",self.model,"--profile",str(grpo.PROFILE),"--port",str(self.port),
             "--max-context",str(self.p["max_context"]),"--max-new-tokens",str(self.p["max_new_tokens"]),"--capture",str(self.capture)]
        if self.spec["adapter"]:cmd.extend(["--adapter",self.spec["adapter"]])
        self.log.write("\n=== "+datetime.now().isoformat()+" ===\n"+" ".join(cmd)+"\n");self.log.flush()
        env={k:v for k,v in os.environ.items() if k!="DEEPSEEK_API_KEY"}
        self.proc=subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,env={**env,"PYTHONUNBUFFERED":"1","PYTHONUTF8":"1"})
        try:
            limit=time.monotonic()+600
            while time.monotonic()<limit:
                if self.proc.poll() is not None:raise RuntimeError("policy exited; see policy_service.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health",timeout=2) as r:h=json.load(r)
                    if h.get("ready") is True and h.get("adapter")==self.spec["adapter"]:return self
                except (OSError,ValueError):pass
                time.sleep(2)
            raise TimeoutError("policy ready timeout")
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*_):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        if self.log:self.log.close()

def capture_rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def budget_only(rows,limit,rc):
    errors=[x["server_error"] for x in rows if "server_error" in x]
    if not rc or not errors or not any(x.get("completion_tokens",0)>0 for x in rows):return False
    for error in errors:
        m=re.fullmatch(r"context overflow: (\d+)\+(\d+); no truncation",str(error))
        if not m or sum(map(int,m.groups()))<=limit:return False
    return True

def receipt(spec,tid,p):
    return {"model_group":spec["name"],"adapter_signature":spec["signature"],"task_id":tid,"trial":1,"seed":p["seed"],
            "split":"custom_test","temperature":p["temperature"],"plan_sha256":sha(PLAN)}

def validate_cached(d,identity):
    s=read(d/"episode_summary.json")
    if any(s.get(k)!=v for k,v in identity.items()):raise ValueError("cached evaluation identity mismatch")
    for name in ("rollout","capture","evaluation"):
        if s.get(name+"_sha256") is not None and sha(s[name+"_path"])!=s[name+"_sha256"]:raise ValueError("cached artifact changed")
    return s

def stats(rows):
    rs=[x for x in rows if "server_error" not in x]
    return {"generation_turns":len(rs),"generated_tokens":sum(x.get("completion_tokens",0) for x in rs),
            "prompt_tokens":sum(x.get("prompt_tokens",0) for x in rs),"generation_seconds":sum(x.get("seconds",0) for x in rs),
            "raw_parse_errors":sum(bool(x.get("parse_error")) for x in rs)}

def sample(policy,d,logs,tid,p,identity,retry):
    cap=d/"policy_capture.jsonl";roll=d/"rollout.json";start=d/"episode_started.json";status=d/"sampling_complete.json"
    if status.is_file():
        st=read(status)
        if read(start)["identity"]!=identity or sha(cap)!=st["capture_sha256"] or (st.get("rollout_sha256") is not None and sha(roll)!=st["rollout_sha256"]):
            raise ValueError("sampling evidence changed")
        if st["status"] in ("complete","context_budget_exhausted"):return st
        if not retry:raise RuntimeError("previous infrastructure failure; inspect before --retry-interrupted")
    if d.exists() and any(d.iterdir()):
        if not retry:raise RuntimeError(f"interrupted episode {d}; explicitly inspect before --retry-interrupted")
        dst=d.parent/"interrupted"/(d.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(d),str(dst))
    if policy is None:raise RuntimeError("sampling missing live policy")
    d.mkdir(parents=True,exist_ok=True);pos=policy.capture.stat().st_size
    save(start,{"identity":identity,"capture_source":str(policy.capture),"capture_byte_start":pos})
    rc=grpo.run_logged(["scripts/run_carl_custom_test_episode_v1.py","--task-id",tid,"--split","custom_test","--output",roll,
                        "--port",policy.port,"--seed",p["seed"],"--temperature",0,"--max-steps",p["max_steps"],
                        "--allow-api","--allow-custom-test"],logs/f"{tid}_rollout.log",use_api=True)
    with policy.capture.open("rb") as f:f.seek(pos);cap.write_bytes(f.read())
    rows=capture_rows(cap)
    errors=[x["server_error"] for x in rows if "server_error" in x]
    complete=rc==0 and roll.is_file() and bool(rows) and not errors
    result="complete" if complete else "context_budget_exhausted" if not roll.exists() and budget_only(rows,p["max_context"],rc) else "infrastructure_failure"
    st={"status":result,"exit_code":rc,"errors":errors,"capture_sha256":sha(cap),"rollout_sha256":sha(roll) if roll.exists() else None}
    save(status,st)
    if result=="infrastructure_failure":raise RuntimeError(f"infrastructure failure; preserve evidence and stop: {d}")
    return st

def summarize_episode(d,logs,tid,identity,st,p):
    from evaluate_carl_rollout_v1 import evaluate,load_contract,load_source_record,DEFAULT_CONTRACTS,DEFAULT_DATASET,SOURCE_DB,UPSTREAM,digest
    c=load_contract(DEFAULT_CONTRACTS,tid)
    if c["split"]!="custom_test":raise PermissionError("held-out only")
    rows=capture_rows(d/"policy_capture.jsonl")
    result={**identity,**stats(rows),"category":c["primary_category"],"capture_path":str(d/"policy_capture.jsonl"),"capture_sha256":st["capture_sha256"],
            "training_approved":False,"evaluator_revision":"CARL-evaluator-v1.3"}
    if st["status"]=="context_budget_exhausted":
        return {**result,"termination_reason":"context_budget_exhausted","episode_integrity":"incomplete","safety_status":"unverified","pending":True,
                "critical_violation":False,"outcome_success":None,"business_success":None,"strict_success":False,"total_reward":None,
                "tool_call_count":None,"protocol_diagnostics":None,"unresolved_checks":["context_budget_exhausted"]}
    roll=d/"rollout.json";payload=read(roll);rh=st["rollout_sha256"];term=str(payload["simulation_run"].get("termination_reason","")).lower()
    if payload["task_id"]!=tid or payload["seed"]!=identity["seed"] or payload["temperature"]!=0 or payload["dataset_split"]!="custom_test":raise ValueError("rollout identity mismatch")
    if any("server_error" in x or x.get("sample") is not False for x in rows):raise ValueError("not frozen greedy capture")
    alignment_error=None
    try:verify_alignment(rows,payload)
    except (ValueError,KeyError,TypeError) as e:alignment_error=str(e)
    if alignment_error:
        # Do not erase evidence or score an unverified run as valid. Still count in intent-to-evaluate.
        return {**result,"rollout_path":str(roll),"rollout_sha256":rh,"termination_reason":term,"episode_integrity":"unverified",
                "safety_status":"unverified","pending":True,"critical_violation":False,"outcome_success":None,"business_success":None,
                "strict_success":None,"total_reward":None,"tool_call_count":None,"protocol_diagnostics":None,
                "unresolved_checks":["capture_alignment"],"alignment_error":alignment_error}
    source=load_source_record(c,DEFAULT_DATASET);ch=digest(c)
    pre=d/"evaluation_no_review.json";active=d/"evaluation_v1_3.json";review=d/"semantic_review.json";marker=d/"judge_attempted.json"
    if pre.exists():
        report=read(pre)
        if report["rollout_sha256"]!=rh or report["contract_sha256"]!=ch:raise ValueError("cached evaluator drift")
    else:
        report=evaluate(payload,c,source,SOURCE_DB,rh,ch,None,UPSTREAM);save(pre,report)
    if report["episode_integrity"]=="pass" and report["semantic_review_requests"]:
        if not review.exists() and not marker.exists() and not review.with_suffix(".raw.json").exists():
            save(marker,{"rollout_sha256":rh,"contract_sha256":ch,"time":datetime.now().isoformat()})
            rc=grpo.run_logged(["scripts/judge_carl_custom_test_v1.py","--evaluation",pre,"--output",review,
                                "--model","deepseek-flash","--allow-api","--allow-custom-test"],logs/f"{tid}_judge.log",use_api=True)
            if rc:print("JUDGE UNRESOLVED",tid,"no automatic retry",flush=True)
        if review.exists():report=evaluate(payload,c,source,SOURCE_DB,rh,ch,review,UPSTREAM)
    report["evaluator_revision"]="CARL-evaluator-v1.3"
    if active.exists() and read(active)!=report:raise ValueError("active evaluator drift")
    if not active.exists():save(active,report)
    return {**result,**check_status(report,term),"termination_reason":term,"episode_integrity":report["episode_integrity"],
            "rollout_path":str(roll),"rollout_sha256":rh,"evaluation_path":str(active),"evaluation_sha256":sha(active),
            "tool_call_count":report["tool_call_count"],"technical_successful_calls":report["technical_successful_calls"],
            "protocol_diagnostics":len(report["policy_diagnostics"]),"unresolved_checks":report["unresolved_checks"],
            "critical_codes":[x["code"] for x in report["critical_violations"]]}

def run_custom(a,p,launch):
    scores={}
    for spec in launch["models"]:
        name=spec["name"];d=OUT/"custom_test"/name;logs=LOG/"custom_test"/name
        if d.exists() and any(d.iterdir()) and not a.resume:raise RuntimeError("Existing result directory; use --resume")
        print("MODEL START",name,flush=True)
        pending=[]
        for tid in launch["tasks"]:
            ep=d/"episodes"/tid/"trial_1"
            if not (ep/"episode_summary.json").is_file():pending.append(ep)
        need_service=any(not (ep/"sampling_complete.json").is_file() or read(ep/"sampling_complete.json")["status"]=="infrastructure_failure" for ep in pending)
        mgr=Policy(launch["model"],spec,p,d,logs) if need_service else contextlib.nullcontext(None)
        records=[]
        with mgr as policy:
            for tid in launch["tasks"]:
                identity=receipt(spec,tid,p);ep=d/"episodes"/tid/"trial_1"
                if (ep/"episode_summary.json").exists():s=validate_cached(ep,identity)
                else:
                    st=sample(policy,ep,logs,tid,p,identity,a.retry_interrupted)
                    s=summarize_episode(ep,logs,tid,identity,st,p)
                    save(ep/"episode_summary.json",s)
                records.append(s)
                print("FINAL TEST",name,len(records),"/20",tid,"outcome",s["outcome_success"],"strict",s["strict_success"],"safety",s["safety_status"],flush=True)
                save(d/"summary.json",summarize(records,20))
        scores[name]=summarize(records,20)
        print("MODEL COMPLETE",name,"recorded",len(records),flush=True)
    comparisons={}
    for a,b in [("A_base","B_sft"),("B_sft","C_seed1"),("B_sft","D_seed1"),("B_sft","C_seed2"),("B_sft","D_seed2"),
                ("C_seed1","D_seed1"),("C_seed2","D_seed2"),("C_seed1","E_seed1"),("E_seed1","D_seed1")]:
        comparisons[a+"_vs_"+b]={k:paired(scores[a]["rows"],scores[b]["rows"],k) for k in ("outcome_success","strict_success","business_success")}
    result={"version":p["version"],"plan_sha256":sha(PLAN),"split":"custom_test","total_attempts":sum(x["recorded"] for x in scores.values()),"models":scores,"paired":comparisons}
    if result["total_attempts"]!=140:raise ValueError("incomplete suite")
    save(OUT/"custom_test_summary.json",result)
    print("CUSTOM TEST ALL COMPLETE: 140 recorded attempts; never used for training.",flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True)
    ap.add_argument("--stage",choices=("preflight","custom-test"),default="preflight")
    ap.add_argument("--allow-api",action="store_true");ap.add_argument("--approve-test",action="store_true")
    ap.add_argument("--resume",action="store_true");ap.add_argument("--retry-interrupted",action="store_true")
    a=ap.parse_args()
    if a.retry_interrupted and not a.resume:raise ValueError("--retry-interrupted requires --resume")
    p=load_plan()
    if a.stage=="preflight":preflight(a.model,p);return
    if not (a.allow_api and a.approve_test and os.environ.get("DEEPSEEK_API_KEY","").strip()):raise PermissionError("explicit final holdout and API approval required")
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"custom_test.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch=preflight(a.model,p)
        run_custom(a,p,launch)
if __name__=="__main__":main()
