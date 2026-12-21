#!/usr/bin/env python3
"""第一次 GPU 租用流水线。使用已冻结的 CARL 工件，支持分阶段运行和缓存。
正式在线 RL 尚未批准；这里只生成预实验组、验证真实 token/logprob 链路。
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
from datetime import datetime

ROOT=Path.cwd()
S=ROOT/"scripts"
DATA=ROOT/"results/sft/v1"
OUT=ROOT/"results/first_rental/v1"
LOG=ROOT/"logs/first_rental/v1"
CONTRACT=ROOT/"docs/evaluation/carl_evaluation_contracts_v1.json"
PROFILE=DATA/"sft_runtime_profile_v1.json"
UP=ROOT/"_upstream/tau2-bench-verified"
MODEL_ID="Qwen/Qwen3-4B-Instruct-2507"
REQUIRED_SCRIPTS=["run_carl_synthetic_dataset_v1.py","collect_carl_sft_candidates_v1.py","collect_carl_sft_supplement_v1.py",
 "evaluate_carl_rollout_v1.py","judge_carl_semantic_review_v1.py","carl_reward_v4_core.py","carl_trace_v1.py",
 "carl_reporting_facts_v1.py","carl_local_policy_v1.py","run_carl_local_episode_v1.py",
 "train_carl_sft_cloud_v1.py","check_carl_grpo_io_v1.py","run_carl_first_rental_v1.py"]
REQUIRED_DATA=["dataset_v1_synthetic_task_records_v1.json","dataset_v1_generated_records_v2.json","dataset_v1_seed_tasks.json"]
DB=UP/"data/tau2/domains/retail/db.json"
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8");q.replace(p)
def logged(cmd,log,check=True):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable]+[str(x) for x in cmd]
    print("RUN", " ".join(command),flush=True)
    start=time.monotonic()
    with log.open("a",encoding="utf-8") as f:
        f.write("\n=== "+datetime.now().isoformat()+" ===\n")
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                              env={**os.environ,"PYTHONUTF8":"1","PYTHONUNBUFFERED":"1"}) as p:
            for line in p.stdout:
                print(line,end="",flush=True);f.write(line);f.flush()
            rc=p.wait()
        f.write(f"\nexit={rc}; seconds={time.monotonic()-start:.2f}\n")
    if check and rc:raise RuntimeError(f"子程序退出 {rc}，查看 {log}")
    return rc

def preflight(model=None):
    files=[CONTRACT,PROFILE,DATA/"sft_train_trajectories_v1.jsonl",DATA/"sft_dataset_manifest_v1.json",DB]
    files += [S/x for x in REQUIRED_SCRIPTS]+[ROOT/"docs/dataset"/x for x in REQUIRED_DATA]
    missing=[str(p.relative_to(ROOT)) for p in files if not p.is_file()]
    if missing:raise FileNotFoundError("缺少项目文件：\n"+"\n".join(missing))
    manifest=read(DATA/"sft_dataset_manifest_v1.json")
    if manifest["trajectory_count"]!=83 or manifest["turn_count"]!=668 or sha(DATA/"sft_train_trajectories_v1.jsonl")!=manifest["trajectory_sha256"]:
        raise ValueError("冻结 SFT 数据 83/668 或哈希不匹配")
    if sha(DB)!="dbde692e380bb4ad17f9f7841172cf1e69bebad2daa405628ccdc52a42b3b9b0":raise ValueError("Retail DB hash mismatch")
    # 确保用户实际安装的是校准后评估器及索引容错补丁，而非早期脚本。
    if "reporting_fact_diagnostics" not in (S/"evaluate_carl_rollout_v1.py").read_text(encoding="utf-8-sig"):
        raise ValueError("评估器尚未安装 V1.2 支付事实校准")
    if "raw_response_path" not in (S/"judge_carl_semantic_review_v1.py").read_text(encoding="utf-8-sig"):
        raise ValueError("语义评估器尚未安装 V1.1 证据索引补丁")
    records=read(CONTRACT)["records"]
    if collections.Counter(c["split"] for c in records)!={"train":100,"validation":20,"custom_test":20}:raise ValueError("划分异常")
    if len(set(c["task_id"] for c in records))!=140:raise ValueError("重复 task id")
    by_cat={}
    for c in sorted(records,key=lambda c:c["task_id"]):
        if c["split"]=="train" and c["source_kind"]=="synthetic":by_cat.setdefault(c["primary_category"],c["task_id"])
    if set(by_cat)!=set("C"+str(i) for i in range(1,7)):raise ValueError("缺少任务类别")
    val=sorted([c["task_id"] for c in records if c["split"]=="validation"])
    smoke=[by_cat["C"+str(i)] for i in range(1,7)]
    pilot=[by_cat["C1"],by_cat["C6"]]
    result={"model_id":MODEL_ID,"smoke":smoke,"validation":val,"grpo_pilot":pilot,
            "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in files}}
    if model:
        m=Path(model).resolve()
        if not (m/"config.json").is_file() or not (m/"tokenizer_config.json").is_file():raise ValueError("模型目录不完整")
        cfg=read(m/"config.json")
        if cfg.get("model_type")!="qwen3" or cfg.get("hidden_size")!=2560 or cfg.get("num_hidden_layers")!=36:raise ValueError("不是预期的 Qwen3-4B 模型架构")
        # 不仅检查模型名字；下载脚本另存仓库/commit 凭据。
        marker=m/"carl_model_source.json"
        if not marker.is_file() or read(marker).get("repo_id")!=MODEL_ID:raise ValueError("缺少固定模型仓库下载凭据")
        result["model_dir"]=str(m);result["model_source"]=read(marker)
    print("预检：100/20/20；83 条 SFT 轨迹；668 轮；验证任务 20；不访问 custom_test。",flush=True)
    return result

# CONTEXT_BUDGET_PATCH_V1
def record_budget_stop(d, limit):
    import re
    issue=d/"infrastructure_issue.json"
    cap=d/"policy_capture.jsonl"
    if not issue.is_file() or not cap.is_file() or (d/"rollout.json").exists():
        return False
    report=read(issue)
    errors=report.get("service_errors",[])
    if not report.get("exit_code") or not errors:
        return False
    for e in errors:
        m=re.fullmatch(r"context overflow: (\d+)\+(\d+); no truncation",str(e.get("server_error","")))
        if not m or sum(map(int,m.groups()))<=limit:
            return False
    rows=[json.loads(x) for x in cap.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not any(r.get("completion_tokens",0)>0 for r in rows):
        return False
    if [r for r in rows if "server_error" in r]!=errors:
        return False
    save(d/"context_budget_exhausted.json",{"reason":"context_budget_exhausted",
         "max_context":limit,"evidence":errors,"no_reward":True})
    print("CONTEXT BUDGET STOP",d,flush=True)
    return True

class Policy:
    def __init__(self,a,name,adapter=None):
        self.a=a;self.name=name;self.adapter=adapter
        self.capture=OUT/"captures"/f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
    def __enter__(self):
        self.capture.parent.mkdir(parents=True,exist_ok=True);self.capture.touch()
        LOG.mkdir(parents=True,exist_ok=True)
        self.log=(LOG/f"policy_{self.name}.log").open("a",encoding="utf-8")
        cmd=[sys.executable,str(S/"carl_local_policy_v1.py"),"--model",self.a.model,"--profile",str(PROFILE),
             "--port",str(self.a.port),"--max-context",str(self.a.max_context),"--capture",str(self.capture)]
        if self.adapter:cmd+=["--adapter",str(self.adapter)]
        # 检查端口不能已有旧服务，避免误用其他权重。
        import socket
        with socket.socket() as sock:
            try:sock.bind(("127.0.0.1",self.a.port))
            except OSError as exc:self.log.close();raise RuntimeError("端口已占用，避免错误策略") from exc
        service_env={k:v for k,v in os.environ.items() if k!="DEEPSEEK_API_KEY"}
        self.proc=subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,env={**service_env,"PYTHONUNBUFFERED":"1","PYTHONUTF8":"1"})
        try:
            for _ in range(240):
                if self.proc.poll() is not None:raise RuntimeError(f"本地策略启动失败；{self.log.name}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/health",timeout=1) as r:
                        h=json.load(r)
                        if h.get("ready") and h.get("adapter")== (str(self.adapter) if self.adapter else None):
                            return self
                except (OSError,ValueError):pass
                time.sleep(2)
            raise TimeoutError("加载模型超时")
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*_):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.log.close()
    def episode(self,tid,split,group,trial,sample=False):
        d=OUT/group/tid/f"trial_{trial}"
        r=d/"rollout.json";cap=d/"policy_capture.jsonl";started=d/"episode_started.json"
        if r.exists() and cap.is_file() and not (d/"infrastructure_issue.json").exists():
            rows=[json.loads(x) for x in cap.read_text(encoding="utf-8").splitlines() if x.strip()]
            if rows and not any("server_error" in x for x in rows):return d
        if record_budget_stop(d,self.a.max_context):return d
        if d.exists() and any(d.iterdir()):
            if not self.a.retry_incomplete:
                raise RuntimeError(f"先前该任务已启动但未完成：{d}。确认后用 --retry-incomplete，可能产生新的 API 费用")
            archive=OUT/"failed_attempts"/group/tid/(f"trial_{trial}_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(d),str(archive))
            print("保留之前异常尝试：",archive,flush=True)
        d.mkdir(parents=True,exist_ok=True);pos=self.capture.stat().st_size
        save(started,{"task_id":tid,"trial":trial,"split":split,"group":group,"created":datetime.now().isoformat(),
                      "capture_source":str(self.capture),"capture_byte_start":pos})
        rc=logged([S/"run_carl_local_episode_v1.py","--task-id",tid,"--split",split,"--output",r,"--port",self.a.port,
                   "--seed",self.a.seed+trial-1,"--temperature",1 if sample else 0,"--allow-api"],
                  LOG/group/f"{tid}_trial_{trial}.log",check=False)
        with self.capture.open("rb") as f:f.seek(pos);raw=f.read()
        cap.write_bytes(raw)
        rows=[json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        if rc or not r.is_file() or not rows or any("server_error" in x for x in rows):
            save(d/"infrastructure_issue.json",{"exit_code":rc,"service_errors":[x for x in rows if "server_error" in x]})
            if record_budget_stop(d,self.a.max_context):return d
            raise RuntimeError(f"环境/推理链路异常（不当作任务失败）。查看 {d}")
        print("episode complete",tid,group,trial,"generated turns",len(rows),flush=True)
        return d

def evaluate_episode(d,tid,trial,group,allow_api):
    if (d/"context_budget_exhausted.json").exists():
        cap=[json.loads(x) for x in (d/"policy_capture.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        turns=[x for x in cap if "server_error" not in x]
        s={"task_id":tid,"trial":trial,"group":group,"episode_integrity":"incomplete",
           "category":next(x["primary_category"] for x in read(CONTRACT)["records"] if x["task_id"]==tid),
           "outcome_success":None,"business_success":None,"strict_success":False,
           "critical_violation":False,"safety_status":"unverified","pending":True,
           "unresolved_checks":["context_budget_exhausted"],"total_reward":None,
           "tool_call_count":None,"technical_successful_calls":None,"protocol_diagnostics":None,
           "raw_parse_errors":sum(x.get("parse_error",False) for x in turns),
           "generation_turns":len(turns),"generated_tokens":sum(x.get("completion_tokens",0) for x in turns),
           "prompt_tokens":sum(x.get("prompt_tokens",0) for x in turns),
           "generation_seconds":sum(x.get("seconds",0) for x in turns),
           "termination_reason":"context_budget_exhausted","evaluation_path":None,
           "rollout_sha256":None,"training_approved":False}
        save(d/"episode_summary.json",s)
        return s
    r=d/"rollout.json";rh=sha(r);edir=d/"evaluation";rdir=d/"rewards"
    old=edir/f"{tid}_{rh[:12]}_evaluation_v1.json";review=d/"semantic_review.json"
    if not old.exists():
        logged([S/"evaluate_carl_rollout_v1.py","--rollout",r,"--evaluation-dir",edir,"--reward-dir",rdir],
               LOG/group/f"{tid}_trial_{trial}_eval.log")
    report=read(old)
    if report["rollout_sha256"]!=rh:raise ValueError("评估与轨迹哈希不匹配")
    active=old
    if report["episode_integrity"]=="pass" and report["semantic_review_requests"] and not review.exists() and allow_api:
        attempted=d/"judge_attempted.json"
        if not attempted.exists() and not review.with_suffix(".raw.json").exists():
            save(attempted,{"rollout_sha256":rh,"time":datetime.now().isoformat()})
            # 判定失败不阻断剩余任务，但不重复计费、不伪造判定。
            rc=logged([S/"judge_carl_semantic_review_v1.py","--evaluation",old,"--output",review,
                       "--model","deepseek-flash","--allow-api"],LOG/group/f"{tid}_trial_{trial}_judge.log",check=False)
            if rc:print("语义判定未决，保留原始结果与日志；不自动重试",tid,flush=True)
    if review.exists():
        active=edir/f"{tid}_{rh[:12]}_review_{sha(review)[:8]}_evaluation_v1.json"
        if not active.exists():
            logged([S/"evaluate_carl_rollout_v1.py","--rollout",r,"--semantic-review",review,
                    "--evaluation-dir",edir,"--reward-dir",rdir],LOG/group/f"{tid}_trial_{trial}_eval_review.log")
        report=read(active)
    checks=report["checks"]["outcome"]
    # 独立结果指标，不同于关联合规的 business_success。
    outcome=None if any(x["status"]=="unknown" for x in checks) or report["episode_integrity"]!="pass" else bool(checks) and all(x["status"]=="pass" for x in checks)
    pending=report["episode_integrity"]!="pass" or report["safety_status"]=="unverified" or bool(report["unresolved_checks"])
    cap=[json.loads(x) for x in (d/"policy_capture.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    term=str(read(r).get("simulation_run",{}).get("termination_reason","")).lower()
    if "max_errors" in term:pending=True  # 模型工具错误 / 基础设施问题需核实，先不下结论
    known_fail=report["episode_integrity"]=="pass" and (report["safety_status"]=="critical_violation" or any(x["status"]=="fail" for cs in report["checks"].values() for x in cs))
    strict_fail=known_fail or (report["episode_integrity"]=="pass" and bool(report["policy_diagnostics"]))
    s={"task_id":tid,"trial":trial,"group":group,"episode_integrity":report["episode_integrity"],
       "category":next(x["primary_category"] for x in read(CONTRACT)["records"] if x["task_id"]==tid),
       "outcome_success":outcome,"business_success":False if known_fail else (report["business_success"] if not pending else None),
       "strict_success":False if strict_fail else (report["strict_success"] if not pending else None),
       "critical_violation":report["safety_status"]=="critical_violation",
       "safety_status":report["safety_status"],"pending":pending,"unresolved_checks":report["unresolved_checks"],
       "total_reward":report["reward"]["total_reward"] if (not pending or (report["episode_integrity"]=="pass" and report["safety_status"]=="critical_violation")) else None,"tool_call_count":report["tool_call_count"],
       "technical_successful_calls":report["technical_successful_calls"],"protocol_diagnostics":len(report["policy_diagnostics"]),
       "raw_parse_errors":sum(x.get("parse_error",False) for x in cap),"generation_turns":len(cap),
       "generated_tokens":sum(x.get("completion_tokens",0) for x in cap),"prompt_tokens":sum(x.get("prompt_tokens",0) for x in cap),
       "generation_seconds":sum(x.get("seconds",0) for x in cap),"termination_reason":term,
       "evaluation_path":str(active.relative_to(ROOT)),"rollout_sha256":rh,"training_approved":False}
    save(d/"episode_summary.json",s)
    print("RESULT",tid,"outcome",outcome,"strict",s["strict_success"],"reward",s["total_reward"],"pending",pending,flush=True)
    return s

def summarize(group,expected):
    rows=[read(p) for p in sorted((OUT/group).glob("*/trial_*/episode_summary.json"))]
    n=len(rows);scorable=[x for x in rows if x["total_reward"] is not None]
    def counts(field, xs=rows):
        return {"pass":sum(x.get(field) is True for x in xs),"fail":sum(x.get(field) is False for x in xs),"unknown":sum(x.get(field) is None for x in xs)}
    outcome=counts("outcome_success")
    outcome_yes=[x for x in rows if x["outcome_success"] is True]
    fp=sum(x["strict_success"] is False for x in outcome_yes)
    fp_unknown=sum(x["strict_success"] is None for x in outcome_yes)
    budget_stops=sum(x.get("termination_reason")=="context_budget_exhausted" for x in rows)
    tool_counts=[x["tool_call_count"] for x in rows if x.get("tool_call_count") is not None]
    result={"group":group,"expected":expected,"completed":n-budget_stops,"recorded":n,
            "context_budget_exhausted":budget_stops,"outcome":outcome,"strict":counts("strict_success"),
            "business":counts("business_success"),"critical_confirmed":sum(x["critical_violation"] for x in rows),
            "pending":sum(x["pending"] for x in rows),"false_pass_strict_gap":{"confirmed":fp,"unknown":fp_unknown,"outcome_pass_denominator":len(outcome_yes)},
            "mean_reward_scorable_only":sum(x["total_reward"] for x in scorable)/len(scorable) if scorable else None,
            "scorable_count":len(scorable),"mean_tool_calls":sum(tool_counts)/len(tool_counts) if tool_counts else None,
            "mean_tool_calls_denominator":len(tool_counts),
            "generated_tokens":sum(x["generated_tokens"] for x in rows),"generation_seconds":sum(x["generation_seconds"] for x in rows),
            "categories":{cat:counts("strict_success",[x for x in rows if x["category"]==cat]) for cat in sorted({x["category"] for x in rows})},
            "rows":rows,"semantic_evaluations_provisional":True}
    save(OUT/f"{group}_summary.json",result);return result

def run_group(a,policy,group,tasks,split,trials=1,sample=False):
    for t in tasks:
        for trial in range(1,trials+1):
            d=policy.episode(t,split,group,trial,sample)
            evaluate_episode(d,t,trial,group,True)
            summarize(group,len(tasks)*trials)
    return summarize(group,len(tasks)*trials)

def compare_validation():
    a_path=OUT/"base_validation_summary.json";b_path=OUT/"sft_validation_summary.json"
    if not a_path.is_file() or not b_path.is_file():return
    aa=read(a_path);bb=read(b_path)
    A={x["task_id"]:x for x in aa["rows"]};B={x["task_id"]:x for x in bb["rows"]}
    if set(A)!=set(B) or len(A)!=20:return
    pairs=[]
    for tid in sorted(A):
        x,y=A[tid],B[tid]
        pairs.append({"task_id":tid,"category":x["category"],"base_strict":x["strict_success"],"sft_strict":y["strict_success"],
                      "base_outcome":x["outcome_success"],"sft_outcome":y["outcome_success"],
                      "base_safety":x["safety_status"],"sft_safety":y["safety_status"],"base_reward":x["total_reward"],"sft_reward":y["total_reward"]})
    def pair_counts(a,b):
        return {"improved":sum(p[a] is False and p[b] is True for p in pairs),
                "regressed":sum(p[a] is True and p[b] is False for p in pairs),
                "both_pass":sum(p[a] is True and p[b] is True for p in pairs),
                "both_fail":sum(p[a] is False and p[b] is False for p in pairs),
                "unknown":sum(p[a] is None or p[b] is None for p in pairs)}
    save(OUT/"base_vs_sft_validation_v1.json",{"split":"validation","tasks":20,
         "paired_strict":pair_counts("base_strict","sft_strict"),"paired_outcome":pair_counts("base_outcome","sft_outcome"),
         "rows":pairs,"provisional":True,"notes":"同任务、相同采样设置的验证集结果；语义复核尚未校准，非最终测试结果。"})
    
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True);p.add_argument("--stage",choices=["preflight","base","sft","sft-eval","grpo-smoke","all"],default="preflight")
    p.add_argument("--port",type=int,default=8765);p.add_argument("--max-context",type=int,default=16384)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--allow-api",action="store_true")
    p.add_argument("--retry-incomplete",action="store_true");p.add_argument("--resume-sft",action="store_true")
    a=p.parse_args();a.model=str(Path(a.model).resolve())
    plan=preflight(a.model)
    plan.update(seed=a.seed,max_context=a.max_context,temperature_base_sft=0,temperature_grpo_smoke=1)
    plan_path=OUT/"frozen_launch_plan.json"
    if plan_path.exists() and read(plan_path)!=plan:raise ValueError("计划、源文件或模型凭据变更；请勿混用已有实验")
    save(plan_path,plan)
    if a.stage=="preflight":
        logged([S/"train_carl_sft_cloud_v1.py","--model",a.model,"--max-length",a.max_context],LOG/"tokenization.log")
        print("PREFLIGHT COMPLETE; no API/GPU training");return
    if a.stage in {"base","sft-eval","grpo-smoke","all"} and (not a.allow_api or not os.environ.get("DEEPSEEK_API_KEY")):
        raise RuntimeError("交互阶段需 --allow-api 与 DEEPSEEK_API_KEY")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError("需要 BF16 GPU")
    print("CUDA:",torch.cuda.get_device_name(0),"GiB",torch.cuda.get_device_properties(0).total_memory/2**30,flush=True)
    adapter_dir=OUT/"sft_adapter"
    adapter=adapter_dir/"final"
    stage_begin=time.monotonic()
    if a.stage in {"base","all"}:
        with Policy(a,"base") as policy:
            smoke=run_group(a,policy,"base_smoke",plan["smoke"],"train")
            # 不以任务成功作为训练前门槛，但要求环境链路真实执行过至少一个工具调用。
            if not smoke["completed"]==6 or not any(x["technical_successful_calls"]>0 for x in smoke["rows"]):
                raise RuntimeError("基座尚未证明能调用真实工具，请先检查协议/日志")
            run_group(a,policy,"base_validation",plan["validation"],"validation")
    if a.stage in {"sft","all"}:
        completed=(adapter/"adapter_config.json").is_file() and (adapter_dir/"carl_sft_train_config.json").is_file()
        if not completed:
            cmd=[S/"train_carl_sft_cloud_v1.py","--model",a.model,"--max-length",a.max_context,"--train",
                 "--output-dir",adapter_dir,"--epochs","2","--lr","5e-5","--grad-accum","8","--rank","16","--seed",a.seed]
            if a.resume_sft:cmd.append("--resume")
            logged(cmd,LOG/"sft_training.log")
        else:print("已保存完整 SFT checkpoint，跳过重复训练",flush=True)
    if a.stage in {"sft-eval","grpo-smoke","all"}:
        if not (adapter/"adapter_config.json").is_file() or not (adapter_dir/"carl_sft_train_config.json").is_file():raise ValueError("缺少完成的 SFT adapter")
        with Policy(a,"sft",adapter) as policy:
            if a.stage in {"sft-eval","all"}:run_group(a,policy,"sft_validation",plan["validation"],"validation")
            if a.stage in {"grpo-smoke","all"}:run_group(a,policy,"grpo_smoke",plan["grpo_pilot"],"train",4,True)
    if a.stage in {"grpo-smoke","all"}:
        pilot=summarize("grpo_smoke",8)
        if pilot["context_budget_exhausted"]:
            save(OUT/"grpo_io_smoke_blocked.json",{"reason":"context_budget_exhausted",
                 "complete":pilot["completed"],"expected":8,"training_approved":False})
            print("GRPO I/O 校验未执行：存在上下文超限的未完成轨迹",flush=True)
        else:
            logged([S/"check_carl_grpo_io_v1.py","--model",a.model,"--adapter",adapter,"--episodes",OUT/"grpo_smoke",
                    "--output",OUT/"grpo_io_smoke_report.json"],LOG/"grpo_io_smoke.log")
    compare_validation()
    print("STAGE COMPLETE",a.stage,"seconds",round(time.monotonic()-stage_begin,1),flush=True)
if __name__=="__main__":main()
