#!/usr/bin/env python3
"""第三次租卡：C seed2 -> D seed2 -> E seed1，复用第二次冻结工程。只运行 train。"""
from __future__ import annotations
import argparse,contextlib,json,os,re,shutil,subprocess,sys
from collections import Counter
from pathlib import Path
from carl_grpo_core_v1 import read,save,sha,adapter_signature
from carl_grpo_supplement_core_v1 import group_receipt
import run_carl_grpo_v1 as old

OUT=Path("results/grpo/v1")
LOG=Path("logs/grpo/v1")
PLAN=Path("docs/experiments/carl_grpo_third_rental_plan_v1.json")
ORIGINAL_PLAN_SHA="b40f3071463200881d8ca24fbc05f6578161b4b42b410f7039918da270b42899"
SUCCESS=("formal_C_seed2","formal_D_seed2","formal_E_seed1")
E_UPDATER="scripts/train_carl_grpo_update_e_v1.py"
C_D_UPDATER="scripts/train_carl_grpo_update_v1.py"

def trials_for(batch,r,master,group_size):
    # 与 V1 完全相同的 seed 生成方式；ordinal 从 0 开始。
    base=master+10000+r*100
    return [(t,i+1,base+j*group_size+i) for j,t in enumerate(batch) for i in range(group_size)]

def load_plan():
    if sha(old.PLAN)!=ORIGINAL_PLAN_SHA:
        raise ValueError("第二次租卡原始计划哈希不匹配；不能替换、重建或覆盖")
    ext=read(PLAN); parent=read(old.PLAN)
    if ext["version"]!="CARL-GRPO-third-rental-plan-v1" or ext["parent_plan_sha256"]!=ORIGINAL_PLAN_SHA:
        raise ValueError("增量计划版本错误")
    for path,h in ext["new_source_sha256"].items():
        if sha(path)!=h:raise ValueError("第三次租卡新文件哈希不匹配："+path)
    specs=ext["runs"]
    if tuple(s["name"] for s in specs)!=SUCCESS or [(s["arm"],s["seed_index"],s["master_seed"]) for s in specs]!=[
            ("C",2,20361219),("D",2,20361219),("E",1,parent["seed"])]:
        raise ValueError("运行组或 seed 与冻结配置不一致")
    ids=[r["task_id"] for r in parent["formal_roster"]]
    if len(ids)!=24 or len(set(ids))!=24 or len({x["source_group"] for x in parent["formal_roster"]})!=24 or Counter(
            x["category"] for x in parent["formal_roster"])!={f"C{i}":4 for i in range(1,7)}:
        raise ValueError("原训练 roster 不完整")
    if parent["group_size"]!=4 or parent["tasks_per_round"]!=2 or parent["seed"]!=20261219:
        raise ValueError("原采样计划不一致")
    return parent,ext

def make_launch(model,plan,ext,spec):
    # 用独立目录、独立 optimizer 起点，不能载入旧 C/D 或 pilot 模型继续训练。
    return {"run":spec["name"],"plan_sha256":ORIGINAL_PLAN_SHA,"extension_plan_sha256":sha(PLAN),
            "model":str(Path(model).resolve()),"arm":spec["arm"],"stage":"formal",
            "seed_index":spec["seed_index"],"master_seed":spec["master_seed"],
            "tasks":[x["task_id"] for x in plan["formal_roster"]],"reference_signature":plan["reference_signature"],
            "evaluator_revision":plan["evaluation_version"],"reward":spec["reward"],
            "initial_adapter":str(old.SFT.resolve())}

def validate_existing_directory(out,launch,resume):
    if out.exists() and any(out.iterdir()):
        if not resume:
            raise RuntimeError(f"{out} 已有记录；只允许 --resume 继续，禁止覆盖")
        if not (out/"launch.json").is_file() or read(out/"launch.json")!=launch:
            raise RuntimeError(f"{out} 实验计划/模型/seed 不匹配，拒绝继续")

def historical_receipts(ext,verify_weights):
    for n,h in ext["historical_summary_sha256"].items():
        p=OUT/n/"run_summary.json"
        if sha(p)!=h:raise ValueError("历史实验汇总字节不匹配："+str(p))
        s=read(p)
        if not s["completed"] or not s["actor_updated"] or s["plan_sha256"]!=ORIGINAL_PLAN_SHA:
            raise ValueError("历史实验没有完整更新证据："+n)
        if verify_weights:
            adapter=Path(s["final_actor"])
            if not adapter.resolve().is_relative_to((OUT/n).resolve()):
                raise ValueError("历史模型路径不在原目录")
            if adapter_signature(adapter)!=s["final_adapter_signature"]:
                raise ValueError("历史最终模型哈希不匹配："+n)

def cloud_preflight(model,plan,ext,resume):
    # 原 V1 逐个验证 DB、合同、数据、脚本、SFT 与复评哈希；不修改任一文件。
    if old.preflight(model)!=plan:raise ValueError("原冻结计划漂移")
    historical_receipts(ext,True)
    model=Path(model).resolve()
    idx=read(model/"model.safetensors.index.json")
    shards=set(idx["weight_map"].values())
    if not shards or any(Path(n).name!=n or not n.endswith(".safetensors") or not (model/n).is_file()
                        or (model/n).stat().st_size==0 for n in shards):
        raise ValueError("基座权重分片缺失")
    if os.environ.get("HF_HUB_OFFLINE")!="1" or os.environ.get("TRANSFORMERS_OFFLINE")!="1":
        raise ValueError("请按说明开启本地模型离线模式")
    if os.environ.get("DEEPSEEK_API_BASE","https://api.deepseek.com").rstrip("/")!="https://api.deepseek.com":
        raise ValueError("DeepSeek endpoint 不同于冻结实验")
    for spec in ext["runs"]:
        validate_existing_directory(OUT/spec["name"],make_launch(model,plan,ext,spec),resume)
    # 预检子进程退出后 CUDA context 也释放；不在总控进程持有 GPU。
    code=("import torch,transformers,peft,accelerate; "
          "assert torch.__version__=='2.8.0+cu128'; "
          "assert transformers.__version__=='4.55.4' and peft.__version__=='0.17.1' and accelerate.__version__=='1.10.1'; "
          "assert torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(); "
          "p=torch.cuda.get_device_properties(0); "
          "assert '4090' in p.name and p.total_memory>=23*2**30; "
          "print('GPU',p.name,'VRAM GiB',p.total_memory/2**30,'torch',torch.__version__); "
          "free,total=torch.cuda.mem_get_info(); print('GPU free GiB',free/2**30); assert free>=22*2**30")
    subprocess.run([sys.executable,"-c",code],check=True,env={k:v for k,v in os.environ.items() if k!="DEEPSEEK_API_KEY"})
    for cmd,name in [(["tests/test_carl_grpo_v1.py","--torch"],"original_torch_preflight.log"),
                     (["tests/test_carl_grpo_supplement_v1.py"],"supplement_preflight.log")]:
        if old.run_logged(cmd,LOG/"third_rental"/name):raise RuntimeError("预检单测失败")
    # 每轮最多一份 ~379 MiB checkpoint；按全部36轮可能更新的上界预算。
    # 只对尚未完成的轮次预留空间，避免续跑要求不必要的完整新预算。
    remaining=36-sum((OUT/s["name"]/f"round_{i:03d}"/"round_complete.json").is_file()
                     for s in ext["runs"] for i in range(1,13))
    free=shutil.disk_usage(OUT).free/2**30
    required=max(2.,remaining*.48+2.)
    print(f"data disk free={free:.2f} GiB; conservative remaining need={required:.2f} GiB",flush=True)
    # 仅 preflight 时若空间不足同样停止，不启动 API。人工转移已备份的大压缩包后再来。
    if free<required:raise RuntimeError("数据盘空间不足；不要删除历史结果，请检查已备份的重复压缩包或扩盘")
    print("THIRD RENTAL PREFLIGHT PASSED: original C/D and SFT intact; no API or training",flush=True)

def verify_round_done(d,actor,plan,round_plan):
    s=read(d/"round_complete.json");mp=d/"round_manifest.json"
    if s["round"]!=round_plan["round"] or s["tasks"]!=round_plan["tasks"] or s["actor_before"]!=adapter_signature(actor) or sha(mp)!=s["manifest_sha256"]:
        raise ValueError("已完成回合证据链不一致")
    m=read(mp)
    if m["arm"]!=round_plan["arm"] or m["actor_signature"]!=s["actor_before"] or m["reference_signature"]!=plan["reference_signature"] or m["update_seed"]!=round_plan["update_seed"]:
        raise ValueError("已完成回合 manifest 计划不一致")
    for g in m["groups"]:
        if group_receipt(g["task_id"],g["episodes"],m["arm"],m["group_size"])!=g:
            raise ValueError("已完成回合奖励或 advantage 不一致")
    # 旧更新器的 checkpoint 结构一致，E 也使用同一格式。
    if s["checkpoint"]:
        ck=Path(s["checkpoint"]).resolve()
        if ck!=(d/"checkpoint").resolve():raise ValueError("checkpoint 目录串组")
        a=ck/"adapter";op=ck/"optimizer.pt"
        info=read(ck/"update_report.json")
        if (info["manifest_sha256"]!=s["manifest_sha256"] or info["actor_after"]!=s["actor_after"]
            or not info["reference_unchanged"] or adapter_signature(a)!=s["actor_after"] or sha(op)!=s["optimizer_sha256"]):
            raise ValueError("已完成权重/优化器哈希漂移")
        return s,a,op,s["optimizer_sha256"]
    if s["actor_after"]!=s["actor_before"] or s["actor_updated"] or s["informative_groups"]:
        raise ValueError("skip round inconsistency")
    return s,None,None,None

def run_arm(a,plan,ext,spec):
    arm=spec["arm"];name=spec["name"];master=spec["master_seed"]
    out=OUT/name;log=LOG/name
    launch=make_launch(a.model,plan,ext,spec)
    validate_existing_directory(out,launch,a.resume)
    if not (out/"launch.json").is_file():save(out/"launch.json",launch)
    else:
        if read(out/"launch.json")!=launch:raise ValueError("launch mismatch")
    tasks=launch["tasks"];batches=[tasks[i:i+2] for i in range(0,len(tasks),2)]
    actor=old.SFT.resolve();reference=actor;optimizer=None;optimizer_sha=None
    summary={"run":name,"stage":"formal","arm":arm,"seed_index":spec["seed_index"],"master_seed":master,
             "plan_sha256":ORIGINAL_PLAN_SHA,"extension_plan_sha256":sha(PLAN),"rounds":[],"actor_updated":False}
    existing_complete=(out/"run_summary.json").is_file() and read(out/"run_summary.json").get("completed") is True
    # 完成的实验也验证链条，但重跑时不重写其 summary，不访问 API。
    print(f"===== {name} master_seed={master} reward={spec['reward']} =====",flush=True)
    for ri,batch in enumerate(batches):
        d=out/f"round_{ri+1:03d}";ld=log/d.name
        actor_sig=adapter_signature(actor)
        rp={"round":ri+1,"tasks":batch,"actor":str(actor),"actor_signature":actor_sig,
            "reference_signature":plan["reference_signature"],"arm":arm,"seed_base":master+10000+ri*100,
            "update_seed":master+10000+ri,"run":name}
        pp=d/"round_plan.json";finished=d/"round_complete.json"
        if pp.exists():
            if read(pp)!=rp:raise ValueError("round plan drift")
        else:
            if existing_complete:raise ValueError("完整实验缺少 round_plan")
            save(pp,rp)
        if finished.exists():
            s,new_actor,new_op,new_sha=verify_round_done(d,actor,plan,rp)
            if new_actor is not None:actor,optimizer,optimizer_sha=new_actor,new_op,new_sha
            summary["rounds"].append(s);summary["actor_updated"]|=s["actor_updated"]
            print("RESUME verified round",ri+1,flush=True);continue
        if existing_complete:raise ValueError("完整实验缺少 round_complete")
        defs=[(t,trial,seed,d/"episodes"/t/f"trial_{trial}") for t,trial,seed in trials_for(batch,ri,master,plan["group_size"])]
        # 先检查明确的部分 checkpoint，避免为不可能安全更新的轮次继续消耗 API。
        ck=d/"checkpoint"
        if ck.with_name("checkpoint.partial").exists():
            raise RuntimeError(f"发现 {ck}.partial；保存证据，人工审计后才能重试")
        missing=any(not (p/"episode_summary.json").exists() for _,_,_,p in defs)
        if missing and not a.retry_interrupted:
            for _,_,_,p in defs:
                if p.exists() and any(p.iterdir()) and not (p/"episode_summary.json").exists():
                    raise RuntimeError(f"中断样本 {p}；核对后需 --resume --retry-interrupted")
        mgr=old.Service(Path(a.model).resolve(),actor,plan["max_context"],d,ld) if missing else contextlib.nullcontext(None)
        episodes=[]
        with mgr as service:
            for t,trial,seed,p in defs:
                if (p/"episode_summary.json").exists():
                    ep=old.validate_cached(p,actor_sig,seed,t,trial)
                else:
                    ep=old.sample_episode(service,p,ld,t,trial,seed,plan,actor_sig,a.retry_interrupted)
                episodes.append(ep)
        groups=[group_receipt(t,[e for e in episodes if e["task_id"]==t],arm,plan["group_size"]) for t in batch]
        # 原 C/D manifest schema、目标、归一化一律保持不变。E 只改变组内奖励。
        manifest={"version":"CARL-GRPO-round-v1","round":ri+1,"arm":arm,"group_size":plan["group_size"],
                  "model":str(Path(a.model).resolve()),"actor":str(actor),"reference":str(reference),
                  "actor_signature":actor_sig,"reference_signature":plan["reference_signature"],"groups":groups,
                  "optimizer_checkpoint":str(optimizer) if optimizer else None,"optimizer_checkpoint_sha256":optimizer_sha,
                  "lr":plan["lr"],"clip":plan["clip"],"beta":plan["beta"],"ppo_epochs":plan["ppo_epochs"],
                  "max_context":plan["max_context"],"update_seed":rp["update_seed"]}
        mp=d/"round_manifest.json"
        if mp.exists():
            if read(mp)!=manifest:raise RuntimeError("round manifest differs; no silent update")
        else:save(mp,manifest)
        keys=["task_id","reward_c","reward_d","accepted","reward_std","advantage"]+(["reward_e"] if arm=="E" else [])
        s={"round":ri+1,"tasks":batch,"actor_before":actor_sig,"actor_after":actor_sig,
           "manifest_sha256":sha(mp),"attempted_episodes":len(episodes),
           "accepted_groups":sum(g["accepted"] for g in groups),
           "informative_groups":sum(g["accepted"] and not g["zero_variance"] for g in groups),
           "rewards":[{k:g[k] for k in keys} for g in groups],
           "excluded_episodes":[{"task_id":e["task_id"],"trial":e["trial"],"reason":e["reason"]} for e in episodes if not e["admitted"]],
           "checkpoint":None,"actor_updated":False,"optimizer_sha256":None}
        if s["informative_groups"]:
            if not ck.exists():
                updater=E_UPDATER if arm=="E" else C_D_UPDATER
                if old.run_logged([updater,"--manifest",mp,"--output",ck],ld/"update.log"):
                    raise RuntimeError("更新失败，原始 Actor/rollout 保留；不启动下一组")
            info=read(ck/"update_report.json")
            if info["manifest_sha256"]!=sha(mp) or info["actor_before"]!=actor_sig or not info["reference_unchanged"]:
                raise ValueError("update chain mismatch")
            actor=(ck/"adapter").resolve();optimizer=(ck/"optimizer.pt").resolve();optimizer_sha=sha(optimizer)
            if adapter_signature(actor)!=info["actor_after"] or optimizer_sha!=info["optimizer_sha256"]:
                raise ValueError("checkpoint hash mismatch")
            s.update(checkpoint=str(ck.resolve()),actor_after=info["actor_after"],actor_updated=info["actor_updated"],
                     optimizer_sha256=optimizer_sha,update=info)
        else:
            if ck.exists():raise ValueError("zero-signal round has unexpected checkpoint")
            s["skip_reason"]="no informative complete group; no optimizer update"
        save(finished,s);summary["rounds"].append(s);summary["actor_updated"]|=s["actor_updated"]
        save(out/"run_summary.json",summary)
        print("ROUND COMPLETE",name,ri+1,"accepted",s["accepted_groups"],"informative",s["informative_groups"],"updated",s["actor_updated"],flush=True)
    summary.update(completed=True,final_actor=str(actor),final_adapter_signature=adapter_signature(actor),
                   attempted_episodes=sum(r["attempted_episodes"] for r in summary["rounds"]),
                   accepted_groups=sum(r["accepted_groups"] for r in summary["rounds"]),
                   informative_groups=sum(r["informative_groups"] for r in summary["rounds"]))
    if summary["attempted_episodes"]!=96 or len(summary["rounds"])!=12:raise ValueError("计划预算不一致")
    if existing_complete:
        if read(out/"run_summary.json")!=summary:raise ValueError("完整历史汇总与证据链不一致")
    else:save(out/"run_summary.json",summary)
    print("RUN COMPLETE",name,"actual parameter update",summary["actor_updated"],flush=True)
    # 零更新是真实实验结果，不以结果好坏选择 seed 或替换轨迹。
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["local-check","preflight","train"],default="local-check")
    p.add_argument("--model")
    p.add_argument("--allow-api",action="store_true");p.add_argument("--train",action="store_true")
    p.add_argument("--resume",action="store_true");p.add_argument("--retry-interrupted",action="store_true")
    a=p.parse_args()
    plan,ext=load_plan()
    if a.retry_interrupted and not a.resume:raise ValueError("--retry-interrupted requires --resume")
    if a.stage=="local-check":
        subprocess.run([sys.executable,"-X","utf8","tests/test_carl_grpo_supplement_v1.py"],check=True)
        print("LOCAL CHECK PASSED: 3 runs x 24 train tasks x 4 = 288; no API/GPU",flush=True)
        return
    if not a.model:raise ValueError("--model required")
    if a.stage=="preflight":
        cloud_preflight(a.model,plan,ext,a.resume);return
    if not (a.train and a.allow_api and os.environ.get("DEEPSEEK_API_KEY","").strip()):
        raise PermissionError("明确 --train --allow-api 并配置 DEEPSEEK_API_KEY 才可运行")
    # Linux 训练锁，防止同一实例重复启动本流水线；正常/异常退出都会释放。
    import fcntl
    suite=OUT/"third_rental";suite.mkdir(parents=True,exist_ok=True)
    with (suite/"run.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        cloud_preflight(a.model,plan,ext,a.resume)
        result={"version":ext["version"],"extension_plan_sha256":sha(PLAN),"runs":[],"completed":False}
        for spec in ext["runs"]:
            summary=run_arm(a,plan,ext,spec)
            result["runs"].append({"run":spec["name"],"summary_path":str(OUT/spec["name"]/"run_summary.json"),
              "summary_sha256":sha(OUT/spec["name"]/"run_summary.json"),
              "attempted_episodes":summary["attempted_episodes"],"actor_updated":summary["actor_updated"],
              "final_actor":summary["final_actor"],"final_adapter_signature":summary["final_adapter_signature"]})
            save(suite/"suite_summary.json",result)
        historical_receipts(ext,True)
        if adapter_signature(old.SFT)!=plan["reference_signature"]:raise RuntimeError("SFT changed")
        result.update(completed=True,total_attempted_episodes=sum(x["attempted_episodes"] for x in result["runs"]))
        save(suite/"suite_summary.json",result)
        print("THIRD RENTAL ALL COMPLETE: 288 planned attempts, C seed2 / D seed2 / E seed1",flush=True)
        if not all(x["actor_updated"] for x in result["runs"]):
            print("WARNING: at least one run had no actual parameter update; do not present as trained.",flush=True)
if __name__=="__main__":main()
