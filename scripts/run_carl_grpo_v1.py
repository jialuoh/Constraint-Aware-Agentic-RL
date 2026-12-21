#!/usr/bin/env python3
"""真实 Agentic GRPO：采样进程与更新进程隔离；同一轮 Actor 固定；逐轮保存与断点续跑。"""
from __future__ import annotations
import argparse,contextlib,json,os,re,shutil,socket,subprocess,sys,time,urllib.request
from pathlib import Path
from datetime import datetime
from carl_grpo_core_v1 import read,save,sha,adapter_signature,load_capture,verify_alignment,score_pair,group_receipt
from prepare_carl_grpo_v1 import PLAN,CONTRACT,SFT,RESCORE,PROFILE
ROOT=Path.cwd()
OUT=Path("results/grpo/v1")
LOG=Path("logs/grpo/v1")

def preflight(model):
    plan=read(PLAN)
    if plan["version"]!="CARL-GRPO-plan-v1" or sha(RESCORE)!=plan["rescore_sha256"] or adapter_signature(SFT)!=plan["reference_signature"]:
        raise ValueError("冻结计划、复评汇总或初始 SFT 权重不匹配")
    for p,h in plan["source_sha256"].items():
        if sha(p)!=h:raise ValueError("冻结源文件与本地计划不同："+p)
    model=Path(model).resolve()
    info=read(model/"carl_model_source.json")
    if info.get("repo_id")!=plan["model_id"] or info.get("revision")!=plan["model_revision"]:raise ValueError("base revision mismatch")
    config=read(model/"config.json")
    if config.get("model_type")!="qwen3" or config.get("hidden_size")!=2560 or config.get("max_position_embeddings",0)<plan["max_context"]:
        raise ValueError("unexpected Qwen base/context")
    if not any(model.glob("*.safetensors")):raise ValueError("本地基座权重不完整")
    records={x["task_id"]:x for x in read(CONTRACT)["records"]}
    for t in plan["pilot_tasks"]+[x["task_id"] for x in plan["formal_roster"]]:
        if records[t]["split"]!="train":raise PermissionError("training only")
    if plan["group_size"]!=4 or plan["temperature"]!=1.0:raise ValueError("计划采样参数异常")
    print("Frozen source/model/reference preflight passed.",flush=True)
    return plan

def run_logged(cmd,log,use_api=False):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"PYTHONUTF8":"1","PYTHONUNBUFFERED":"1"}
    if not use_api:env.pop("DEEPSEEK_API_KEY",None)
    command=[sys.executable,"-X","utf8"]+[str(x) for x in cmd]
    with log.open("a",encoding="utf-8") as f:
        f.write("\n=== "+datetime.now().isoformat()+" ===\n"+" ".join(command)+"\n");f.flush()
        proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",env=env)
        try:
            for line in proc.stdout:
                print(line,end="",flush=True);f.write(line);f.flush()
            code=proc.wait()
        except BaseException:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise
        f.write(f"exit={code}\n")
    return code

class Service:
    def __init__(self, model,actor,context,round_dir,log_dir):
        self.model,self.actor,self.context,self.d,self.logs=model,actor,context,round_dir,log_dir
        self.capture=round_dir/"service_capture.jsonl";self.proc=None;self.log=None
    def __enter__(self):
        # 每轮使用当前空闲动态端口，避免旧服务退出后的端口残留。
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));self.port=sock.getsockname()[1]
        self.capture.parent.mkdir(parents=True,exist_ok=True);self.capture.touch()
        self.logs.mkdir(parents=True,exist_ok=True)
        self.log=(self.logs/"policy_service.log").open("a",encoding="utf-8")
        env={**os.environ,"PYTHONUTF8":"1","PYTHONUNBUFFERED":"1"}
        env.pop("DEEPSEEK_API_KEY",None)
        cmd=[sys.executable,"-X","utf8","scripts/carl_local_policy_v1.py","--model",str(self.model),"--adapter",str(self.actor),
             "--profile",str(PROFILE),"--port",str(self.port),"--max-context",str(self.context),"--capture",str(self.capture)]
        self.log.write("\n=== "+datetime.now().isoformat()+" ===\n"+" ".join(cmd)+"\n");self.log.flush()
        self.proc=subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,env=env)
        try:
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if self.proc.poll() is not None:raise RuntimeError("policy service exited, see policy_service.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health",timeout=2) as r:
                        h=json.load(r)
                    if h.get("ready") is True and h.get("adapter")==str(self.actor):return self
                except (OSError,ValueError):pass
                time.sleep(2)
            raise TimeoutError("policy load timed out")
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*_):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        if self.log:self.log.close()

def evaluate(d,logs,tid,trial,plan,actor_sig):
    rollout=d/"rollout.json";capture=d/"policy_capture.jsonl"
    rh=sha(rollout)
    from evaluate_carl_rollout_v1 import evaluate as ev,load_contract,load_source_record,DEFAULT_CONTRACTS,DEFAULT_DATASET,SOURCE_DB,UPSTREAM,digest
    c=load_contract(DEFAULT_CONTRACTS,tid);ch=digest(c)
    if c["split"]!="train":raise PermissionError("non-train")
    payload=read(rollout)
    term=str(payload["simulation_run"].get("termination_reason","")).lower()
    base={"task_id":tid,"trial":trial,"actor_signature":actor_sig,"termination":term,
          "rollout_path":str(rollout),"rollout_sha256":rh,"capture_path":str(capture),"capture_sha256":sha(capture)}
    try:
        turns=load_capture(capture,plan["max_context"],plan["max_new_tokens"])
        verify_alignment(turns,payload)
    except (ValueError,KeyError,TypeError) as exc:
        return {**base,"admitted":False,"reward_c":None,"reward_d":None,"reason":"capture_alignment: "+str(exc)}
    source=load_source_record(c,DEFAULT_DATASET)
    report=ev(payload,c,source,SOURCE_DB,rh,ch,None,UPSTREAM)
    old=d/"evaluation_no_review.json";save(old,report)
    review=d/"semantic_review.json"
    if report["episode_integrity"]=="pass" and report["semantic_review_requests"]:
        # 有真实已完成轨迹后才请求语义检查；禁止自动重试、禁止合成标签。
        save(d/"judge_attempted.json",{"rollout_sha256":rh,"time":datetime.now().isoformat()})
        code=run_logged(["scripts/judge_carl_semantic_review_v1.py","--evaluation",old,"--output",review,
                          "--model","deepseek-flash","--allow-api"],logs/f"{tid}_trial_{trial}_judge.log",use_api=True)
        if code:print("Judge unresolved (no auto retry):",tid,trial,flush=True)
        if review.exists():
            report=ev(payload,c,source,SOURCE_DB,rh,ch,review,UPSTREAM)
    report["evaluator_revision"]=plan["evaluation_version"]
    new=d/"evaluation_v1_3.json";save(new,report)
    reward_c,reward_d,reason=score_pair(report,term)
    return {**base,"evaluation_path":str(new),"evaluation_sha256":sha(new),
            "reward_c":reward_c,"reward_d":reward_d,"admitted":reason is None,"reason":reason,
            "episode_integrity":report["episode_integrity"],"safety_status":report["safety_status"],
            "unresolved_checks":report["unresolved_checks"],"generated_tokens":sum(len(t["completion_ids"]) for t in turns),
            "generation_turns":len(turns),"raw_parse_errors":sum(bool(t["parse_error"]) for t in turns),
            "training_approved":False,"admission_scope":"GRPO-v1 round only; both frozen objectives"}

def validate_cached(d,actor_sig,seed,task,trial):
    e=read(d/"episode_summary.json")
    if e["actor_signature"]!=actor_sig or e["seed"]!=seed or e["task_id"]!=task or e["trial"]!=trial:
        raise ValueError("cached episode belongs to another old policy/seed")
    if e["admitted"]:
        for key,expected in [("rollout_path","rollout_sha256"),("capture_path","capture_sha256"),("evaluation_path","evaluation_sha256")]:
            if sha(e[key])!=e[expected]:raise ValueError("cached episode bytes changed")
    return e

def sample_episode(service,d,logs,tid,trial,seed,plan,actor_sig,retry):
    if (d/"episode_summary.json").exists():
        return validate_cached(d,actor_sig,seed,tid,trial)
    if d.exists() and any(d.iterdir()):
        if not retry:raise RuntimeError(f"previous episode interrupted: {d}; inspect then explicitly use --resume --retry-interrupted (may call API again)")
        dst=d.parent/"interrupted"/(d.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(d),str(dst))
    d.mkdir(parents=True,exist_ok=True)
    seed_record={"task_id":tid,"trial":trial,"seed":seed,"actor_signature":actor_sig}
    save(d/"episode_started.json",seed_record)
    pos=service.capture.stat().st_size
    code=run_logged(["scripts/run_carl_local_episode_v1.py","--task-id",tid,"--split","train",
                    "--output",d/"rollout.json","--port",service.port,"--seed",seed,"--temperature",1,
                    "--max-steps",plan["max_steps"],"--allow-api"],logs/f"{tid}_trial_{trial}_rollout.log",use_api=True)
    with service.capture.open("rb") as f:f.seek(pos);raw=f.read()
    (d/"policy_capture.jsonl").write_bytes(raw)
    rows=[json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    errors=[x["server_error"] for x in rows if "server_error" in x]
    if code or not (d/"rollout.json").exists() or errors or not rows:
        context_only=bool(errors) and all(re.fullmatch(r"context overflow: (\d+)\+(\d+); no truncation",str(x)) for x in errors)
        e={**seed_record,"admitted":False,"reward_c":None,"reward_d":None,
           "reason":"context_budget_exhausted" if context_only else "infrastructure_or_incomplete","exit_code":code,"service_errors":errors}
        save(d/"episode_summary.json",e)
        if not context_only:
            raise RuntimeError("rollout infrastructure failure recorded; stop to avoid wasting API calls. On --resume this attempt stays excluded.")
        return e
    e=evaluate(d,logs,tid,trial,plan,actor_sig)
    e.update(seed=seed)
    save(d/"episode_summary.json",e)
    print("EPISODE",tid,trial,"C",e.get("reward_c"),"D",e.get("reward_d"),"admission",e["admitted"],e.get("reason"),flush=True)
    return e

def run_arm(a,plan,arm):
    stage=a.stage
    run_name="pilot_D" if stage=="pilot" else f"formal_{arm}"
    out=OUT/run_name;log=LOG/run_name
    tasks=plan["pilot_tasks"] if stage=="pilot" else [x["task_id"] for x in plan["formal_roster"]]
    batches=[tasks[i:i+plan["tasks_per_round"]] for i in range(0,len(tasks),plan["tasks_per_round"])]
    actor=SFT.resolve();reference=actor;optimizer=None;optimizer_sha=None
    config={"run":run_name,"plan_sha256":sha(PLAN),"model":str(Path(a.model).resolve()),"arm":arm,"stage":stage,"tasks":tasks,
            "reference_signature":plan["reference_signature"]}
    if out.exists() and any(out.iterdir()):
        if not a.resume or not (out/"launch.json").exists() or read(out/"launch.json")!=config:
            raise RuntimeError("nonempty run; use --resume only for identical plan")
    save(out/"launch.json",config)
    if stage=="formal":
        pilot=OUT/"pilot_D"/"run_summary.json"
        if not pilot.is_file() or not read(pilot)["actor_updated"]:
            raise RuntimeError("real pilot parameter update required before formal experiment")
    summary={"run":run_name,"stage":stage,"arm":arm,"plan_sha256":sha(PLAN),"rounds":[],"actor_updated":False}
    seed_base=plan["seed"]+(0 if stage=="pilot" else 10_000)
    for round_index,batch in enumerate(batches):
        d=out/f"round_{round_index+1:03d}";ld=log/d.name
        actor_sig=adapter_signature(actor)
        round_plan={"round":round_index+1,"tasks":batch,"actor":str(actor),"actor_signature":actor_sig,
                    "reference_signature":plan["reference_signature"],"arm":arm,"seed_base":seed_base+round_index*100}
        if (d/"round_plan.json").exists() and read(d/"round_plan.json")!=round_plan:raise ValueError("round plan drift")
        save(d/"round_plan.json",round_plan)
        finished=d/"round_complete.json"
        if finished.exists():
            s=read(finished)
            if s["actor_before"]!=actor_sig:raise ValueError("checkpoint chain mismatch")
            if sha(d/"round_manifest.json")!=s["manifest_sha256"]:raise ValueError("round manifest changed")
            if s["checkpoint"]:
                actor=Path(s["checkpoint"])/"adapter";optimizer=Path(s["checkpoint"])/"optimizer.pt"
                optimizer_sha=s["optimizer_sha256"]
                if adapter_signature(actor)!=s["actor_after"] or sha(optimizer)!=optimizer_sha:raise ValueError("checkpoint bytes changed")
            summary["rounds"].append(s);summary["actor_updated"]|=s["actor_updated"];save(out/"run_summary.json",summary);continue
        defs=[(t,i+1,seed_base+round_index*100+j*plan["group_size"]+i,d/"episodes"/t/f"trial_{i+1}")
              for j,t in enumerate(batch) for i in range(plan["group_size"])]
        missing=any(not (p/"episode_summary.json").exists() for _,_,_,p in defs)
        episodes=[]
        # Cached episodes do not call API again. A fresh policy service exists only when necessary.
        mgr=Service(Path(a.model).resolve(),actor,plan["max_context"],d,ld) if missing else contextlib.nullcontext(None)
        with mgr as service:
            for t,trial,seed,p in defs:
                if (p/"episode_summary.json").exists():
                    e=validate_cached(p,actor_sig,seed,t,trial)
                else:
                    e=sample_episode(service,p,ld,t,trial,seed,plan,actor_sig,a.retry_interrupted)
                episodes.append(e)
        # Service 已退出，GPU 权重已释放；才允许加载训练模型。
        groups=[group_receipt(t,[e for e in episodes if e["task_id"]==t],arm,plan["group_size"]) for t in batch]
        manifest={"version":"CARL-GRPO-round-v1","round":round_index+1,"arm":arm,"group_size":plan["group_size"],
                  "model":str(Path(a.model).resolve()),"actor":str(actor),"reference":str(reference),
                  "actor_signature":actor_sig,"reference_signature":plan["reference_signature"],"groups":groups,
                  "optimizer_checkpoint":str(optimizer) if optimizer else None,"optimizer_checkpoint_sha256":optimizer_sha,
                  "lr":plan["lr"],"clip":plan["clip"],"beta":plan["beta"],"ppo_epochs":plan["ppo_epochs"],
                  "max_context":plan["max_context"],"update_seed":seed_base+round_index}
        mp=d/"round_manifest.json"
        if mp.exists() and read(mp)!=manifest:raise RuntimeError("round manifest differs; no silent update")
        save(mp,manifest)
        ck=d/"checkpoint"
        s={"round":round_index+1,"tasks":batch,"actor_before":actor_sig,"actor_after":actor_sig,
           "manifest_sha256":sha(mp),"attempted_episodes":len(episodes),"accepted_groups":sum(g["accepted"] for g in groups),
           "informative_groups":sum(g["accepted"] and not g["zero_variance"] for g in groups),
           "rewards":[{k:g[k] for k in ("task_id","reward_c","reward_d","accepted","reward_std","advantage")} for g in groups],
           "excluded_episodes":[{"task_id":e["task_id"],"trial":e["trial"],"reason":e["reason"]} for e in episodes if not e["admitted"]],
           "checkpoint":None,"actor_updated":False,"optimizer_sha256":None}
        if s["informative_groups"]:
            if not ck.exists():
                rc=run_logged(["scripts/train_carl_grpo_update_v1.py","--manifest",mp,"--output",ck],ld/"update.log")
                if rc:raise RuntimeError("actor update failed; original actor and rollout evidence preserved")
            info=read(ck/"update_report.json")
            if info["manifest_sha256"]!=sha(mp) or info["actor_before"]!=actor_sig or not info["reference_unchanged"]:
                raise ValueError("update chain mismatch")
            actor=(ck/"adapter").resolve();optimizer=(ck/"optimizer.pt").resolve();optimizer_sha=sha(optimizer)
            if adapter_signature(actor)!=info["actor_after"] or optimizer_sha!=info["optimizer_sha256"]:
                raise ValueError("checkpoint hash mismatch")
            s.update(checkpoint=str(ck.resolve()),actor_after=info["actor_after"],actor_updated=info["actor_updated"],
                     optimizer_sha256=optimizer_sha,update=info)
        else:
            s["skip_reason"]="no informative complete group; no optimizer update"
        save(finished,s);summary["rounds"].append(s);summary["actor_updated"]|=s["actor_updated"]
        save(out/"run_summary.json",summary)
        print("ROUND COMPLETE",round_index+1,"accepted",s["accepted_groups"],"informative",s["informative_groups"],"updated",s["actor_updated"],flush=True)
    summary.update(completed=True,final_actor=str(actor),final_adapter_signature=adapter_signature(actor),
                   attempted_episodes=sum(r["attempted_episodes"] for r in summary["rounds"]),
                   accepted_groups=sum(r["accepted_groups"] for r in summary["rounds"]),
                   informative_groups=sum(r["informative_groups"] for r in summary["rounds"]))
    save(out/"run_summary.json",summary)
    print("RUN COMPLETE",run_name,"actual parameter update",summary["actor_updated"],flush=True)
    if stage=="pilot" and not summary["actor_updated"]:raise RuntimeError("pilot did not update actor; inspect evidence before formal training")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--stage",choices=["preflight","pilot","formal"],default="preflight")
    p.add_argument("--arm",choices=["C","D","both"],default="D")
    p.add_argument("--allow-api",action="store_true")
    p.add_argument("--train",action="store_true")
    p.add_argument("--approve-formal",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--retry-interrupted",action="store_true")
    a=p.parse_args()
    plan=preflight(a.model)
    if a.stage=="preflight":return
    if not a.allow_api or not a.train or not os.environ.get("DEEPSEEK_API_KEY"):raise PermissionError("online rollout/training requires --allow-api --train and configured DEEPSEEK_API_KEY")
    if a.stage=="pilot" and a.arm!="D":raise ValueError("pilot D only, starts from original SFT")
    if a.stage=="formal" and not a.approve_formal:raise PermissionError("formal training requires separate explicit approval after pilot")
    if a.retry_interrupted and not a.resume:raise ValueError("--retry-interrupted requires --resume")
    # 先运行真实 PyTorch CPU 数值与梯度自检；不合格不烧 API。
    if run_logged(["tests/test_carl_grpo_v1.py","--torch"],LOG/"torch_preflight.log"):raise RuntimeError("torch self-tests failed")
    for arm in (["C","D"] if a.arm=="both" else [a.arm]):run_arm(a,plan,arm)
if __name__=="__main__":main()
