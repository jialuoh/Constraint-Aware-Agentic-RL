#!/usr/bin/env python3
"""从同一轮真实在线采样的完整组更新 LoRA Actor；不生成轨迹、不调用 API。"""
from __future__ import annotations
import argparse,math,os,random,shutil,time
from pathlib import Path
from carl_grpo_core_v1 import read,save,sha,adapter_signature,load_capture,token_objective
from carl_grpo_supplement_core_v1 import group_receipt
# 旧训练器的最小扩展，仅供 E；C/D 使用原始文件。

def completion_logprobs(model,turn,device,checkpoint_vocab=False):
    """输入去掉最后一个 token，最后 C 个位置预测真实 completion；不重分词、不计算 prompt loss。"""
    import torch
    from torch.utils.checkpoint import checkpoint
    prompt,comp=turn["prompt_ids"],turn["completion_ids"]
    x=torch.tensor([prompt+comp[:-1]],dtype=torch.long,device=device)
    target=torch.tensor(comp,dtype=torch.long,device=device)
    C=len(comp)
    z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=C).logits[0]
    if z.ndim!=2 or z.shape[0]!=C:raise ValueError("completion logits alignment failed")
    def chunk_lp(logits,labels):
        f=logits.float()
        return f.gather(1,labels[:,None]).squeeze(1)-torch.logsumexp(f,dim=-1)
    chunks=[]
    for i in range(0,C,64):
        v,t=z[i:i+64],target[i:i+64]
        chunks.append(checkpoint(chunk_lp,v,t,use_reentrant=False) if checkpoint_vocab else chunk_lp(v,t))
    return torch.cat(chunks)

def load_groups(manifest,max_context):
    from carl_grpo_core_v1 import verify_alignment
    accepted=[]; used=set()
    for g in manifest["groups"]:
        # 从保存的单条准入记录重新计算 advantage；避免训练器接收手工指定的梯度权重。
        checked=group_receipt(g["task_id"],g["episodes"],manifest["arm"],manifest["group_size"])
        if checked!=g:raise ValueError("group receipt edited or inconsistent")
        if not g["accepted"]:continue
        episodes=[]
        for ep,a in zip(g["episodes"],g["advantage"]):
            if ep["actor_signature"]!=manifest["actor_signature"]:raise ValueError("mixed old policy versions")
            p=Path(ep["capture_path"]);r=Path(ep["rollout_path"])
            if sha(p)!=ep["capture_sha256"] or sha(r)!=ep["rollout_sha256"]:
                raise ValueError("capture/rollout bytes changed after admission")
            if sha(ep["evaluation_path"])!=ep["evaluation_sha256"]:
                raise ValueError("evaluation bytes changed")
            from carl_grpo_core_v1 import score_pair
            report=read(ep["evaluation_path"])
            if report["task_id"]!=ep["task_id"] or report["rollout_sha256"]!=ep["rollout_sha256"]:
                raise ValueError("evaluation not from episode")
            if score_pair(report,ep["termination"])!=(ep["reward_c"],ep["reward_d"],None):
                raise ValueError("evaluator reward differs from admission")
            turns=load_capture(p,max_context)
            verify_alignment(turns,read(r))
            if any(t["request_id"] in used for t in turns):raise ValueError("duplicated captured assistant turn")
            used.update(t["request_id"] for t in turns)
            episodes.append({"adv":a,"turns":turns,"n":sum(len(t["completion_ids"]) for t in turns),"task_id":g["task_id"],"trial":ep["trial"]})
        accepted.append(episodes)
    return accepted

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    m=read(a.manifest)
    if m["version"]!="CARL-GRPO-round-v1" or m["arm"] != "E":raise ValueError("manifest version")
    if a.output.exists():raise FileExistsError(a.output)
    tmp=a.output.with_name(a.output.name+".partial")
    if tmp.exists():raise FileExistsError(f"partial update exists: {tmp}; preserve/archive before retry")
    groups=load_groups(m,m["max_context"])
    if not groups or not any(g["accepted"] and not g["zero_variance"] for g in m["groups"]):raise ValueError("no informative group; orchestrator should skip without allocating GPU")
    # 防止手动调用时使用不合法超参。
    if not (0<m["lr"]<=1e-3 and 0<m["clip"]<1 and 0<=m["beta"]<=1 and 1<=m["ppo_epochs"]<=4):
        raise ValueError("bad optimization config")
    actor,ref,base=map(Path,(m["actor"],m["reference"],m["model"]))
    if adapter_signature(actor)!=m["actor_signature"] or adapter_signature(ref)!=m["reference_signature"]:raise ValueError("adapter hash mismatch")
    import torch
    import transformers,peft
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    if transformers.__version__!="4.55.4" or peft.__version__!="0.17.1":
        raise RuntimeError("unexpected Transformers/PEFT version; use first-rental environment")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError("BF16 GPU required")
    torch.manual_seed(m["update_seed"]);random.seed(m["update_seed"])
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    base_model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda")
    if getattr(base_model.config,"attention_dropout",0)!=0:raise ValueError("nonzero attention dropout not allowed")
    model=PeftModel.from_pretrained(base_model,str(actor),adapter_name="default",is_trainable=True)
    model.load_adapter(str(ref),adapter_name="reference",is_trainable=False)
    model.set_adapter("default")
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    trainable=[(name,param) for name,param in model.named_parameters() if param.requires_grad]
    if not trainable or any(".default." not in name or "lora_" not in name for name,_ in trainable):
        raise ValueError("only current LoRA Actor may be trainable")
    names=[n for n,_ in trainable];params=[x for _,x in trainable]
    param_identity={n:id(x) for n,x in trainable}
    frozen_ref_before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if ".reference." in n}
    if not frozen_ref_before:raise ValueError("reference LoRA not found")
    initial={n:p.detach().cpu().clone() for n,p in trainable}
    opt=torch.optim.AdamW(params,lr=m["lr"],weight_decay=0.0,betas=(.9,.999),eps=1e-8)
    optimizer_steps=0
    if m.get("optimizer_checkpoint"):
        checkpoint=Path(m["optimizer_checkpoint"])
        if sha(checkpoint)!=m["optimizer_checkpoint_sha256"]:raise ValueError("optimizer state hash mismatch")
        obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if obj["param_names"]!=names:raise ValueError("optimizer parameter order changed")
        opt.load_state_dict(obj["optimizer"])
        optimizer_steps=int(obj["optimizer_steps"])
        if any(g["lr"]!=m["lr"] for g in opt.param_groups):raise ValueError("optimizer learning rate changed")
        del obj
    # 只加载一份基座；先冻结 reference 计算逐 token 概率，所有 PPO epoch 内均固定。
    model.set_adapter("reference")
    for param in model.parameters():param.requires_grad_(False)
    model.eval()
    ref_records=[]
    with torch.no_grad():
        for episodes in groups:
            for ep in episodes:
                for t in ep["turns"]:
                    r=completion_logprobs(model,t,"cuda").float().cpu()
                    if not torch.isfinite(r).all():raise FloatingPointError("nonfinite reference logprobs")
                    t["ref_logprobs"]=r.tolist()
                    ref_records.append({"request_id":t["request_id"],"reference_logprobs":t["ref_logprobs"]})
    # PEFT 切换 adapter 会调整 requires_grad；再次按已保存名称显式设置并检查。
    model.set_adapter("default")
    for n,p in model.named_parameters():p.requires_grad_(n in param_identity)
    if {n:id(p) for n,p in model.named_parameters() if p.requires_grad}!=param_identity:
        raise ValueError("Actor parameter identity changed")
    model.train()
    # 开启训练模式以启用 checkpointing，但关闭 LoRA dropout，保证概率与 rollout 一致。
    for child in model.modules():
        if isinstance(child,torch.nn.Dropout):child.eval()
    epochs=[];old_audit=[];N=len(groups)*m["group_size"]
    for epoch in range(m["ppo_epochs"]):
        opt.zero_grad(set_to_none=True)
        total=pg=kl=ratio_mean=clip_frac=0.;tokens=turns=0
        for episodes in groups:
            for ep in episodes:
                weight=1/(N*ep["n"])
                for t in ep["turns"]:
                    new=completion_logprobs(model,t,"cuda",checkpoint_vocab=True)
                    old=torch.tensor(t["old_logprobs"],device="cuda",dtype=torch.float32)
                    reference=torch.tensor(t["ref_logprobs"],device="cuda",dtype=torch.float32)
                    if epoch==0:
                        diff=(new.detach()-old).abs()
                        mae=float(diff.mean());mx=float(diff.max())
                        old_audit.append({"request_id":t["request_id"],"mean_abs_diff":mae,"max_abs_diff":mx})
                        if not math.isfinite(mae) or mae>=.15 or mx>=1.:
                            raise RuntimeError(f"captured old vs initial Actor replay mismatch {t['request_id']}: {mae},{mx}; no optimizer step")
                    obj,pl,k,r=token_objective(new,old,reference,ep["adv"],m["clip"],m["beta"])
                    loss=obj.sum()*weight
                    total+=float(loss.detach());pg+=float(pl.sum())*weight;kl+=float(k.sum())*weight
                    ratio_mean+=float(r.sum())*weight
                    clip_frac+=float(((r<1-m["clip"]) | (r>1+m["clip"])).float().sum())*weight
                    tokens+=len(t["completion_ids"]);turns+=1
                    loss.backward()
                    del new,old,reference,obj,pl,k,r,loss
        # 单轮完整梯度聚合后才 step；不在 episode 中途更新策略。
        grad=torch.nn.utils.clip_grad_norm_(params,max_norm=1.0,error_if_nonfinite=True)
        grad_norm=float(grad)
        if not math.isfinite(grad_norm):raise FloatingPointError("nonfinite grad")
        if grad_norm>0:
            opt.step();optimizer_steps+=1
        if any(not torch.isfinite(x).all() for x in params):raise FloatingPointError("nonfinite Actor weights")
        stats={"ppo_epoch":epoch+1,"loss":total,"policy_loss":pg,"kl":kl,"ratio_mean":ratio_mean,
               "clip_fraction":clip_frac,"grad_norm_before_clip":grad_norm,"step_performed":grad_norm>0,
               "optimizer_steps_total":optimizer_steps,"assistant_tokens":tokens,"assistant_turns":turns,
               "cuda_peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30}
        print("GRPO UPDATE",stats,flush=True);epochs.append(stats)
    delta=max(float((p.detach().cpu()-initial[n]).abs().max()) for n,p in trainable)
    if any(not torch.equal(p.detach().cpu(),frozen_ref_before[n]) for n,p in model.named_parameters() if n in frozen_ref_before):
        raise RuntimeError("frozen reference changed")
    if adapter_signature(ref)!=m["reference_signature"]:raise RuntimeError("source SFT modified")
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp/"adapter"),selected_adapters=["default"],safe_serialization=True)
    sig=adapter_signature(tmp/"adapter")
    torch.save({"optimizer":opt.state_dict(),"param_names":names,"optimizer_steps":optimizer_steps},tmp/"optimizer.pt")
    save(tmp/"reference_logprobs.json",ref_records)
    save(tmp/"old_logprob_audit.json",old_audit)
    report={"version":"CARL-GRPO-update-v1","actor_before":m["actor_signature"],"actor_after":sig,"reference":m["reference_signature"],
        "manifest_sha256":sha(a.manifest),"accepted_groups":len(groups),"accepted_episodes":N,
        "informative_groups":sum(g["accepted"] and not g["zero_variance"] for g in m["groups"]),
        "epochs":epochs,"optimizer_steps_total":optimizer_steps,
        "max_actor_parameter_delta":delta,"actor_updated":delta>0,"reference_unchanged":True,
        "optimizer_sha256":sha(tmp/"optimizer.pt"),"seconds":time.monotonic()-start,
        "trainable_parameters":sum(p.numel() for p in params)}
    save(tmp/"update_report.json",report)
    tmp.replace(a.output)
    print("UPDATE SAVED",a.output,"max delta",delta,flush=True)
if __name__=="__main__":main()
