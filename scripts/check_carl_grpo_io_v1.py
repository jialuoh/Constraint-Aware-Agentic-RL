#!/usr/bin/env python3
"""真实 SFT 策略采样的旧策略/参考策略 logprob 校验；不训练、不批准在线 RL。"""
import argparse,json,math,statistics
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True);p.add_argument("--adapter",required=True)
    p.add_argument("--episodes",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,local_files_only=True,
                                            trust_remote_code=False,attn_implementation="sdpa").to("cuda")
    model=PeftModel.from_pretrained(model,a.adapter,is_trainable=False);model.eval()
    model.config.use_cache=False
    checks=[]; group_rewards={}; all_integrity=True
    for f in sorted(a.episodes.glob("*/trial_*/episode_summary.json")):
        ep=read(f); reward=ep.get("total_reward")
        group_rewards.setdefault(ep["task_id"],[]).append(reward)
        capture=f.parent/"policy_capture.jsonl"
        if not capture.is_file():raise FileNotFoundError(capture)
        turns=[json.loads(l) for l in capture.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not turns:raise ValueError("No actual generated turns")
        records=[]
        for t in turns:
            prompt,comp,old=t["prompt_ids"],t["completion_ids"],t["old_logprobs"]
            if not t["sample"] or not comp or len(comp)!=len(old):raise ValueError("Incomplete sampling evidence")
            if not all(math.isfinite(v) for v in old):raise ValueError("nonfinite old log probabilities")
            x=torch.tensor([prompt+comp],device="cuda",dtype=torch.long)
            labels=torch.tensor(comp,device="cuda",dtype=torch.long)
            with torch.inference_mode():
                # 最后 C+1 个位置：前 C 个 logits 预测 C 个采样 token。
                logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                             logits_to_keep=len(comp)+1).logits[0,:-1]
                # 按小块计算 fp32 logsumexp，避免大词表中间张量峰值过高。
                vals=[]
                for i in range(0,len(comp),64):
                    z=logits[i:i+64].float()
                    vals.extend((z.gather(1,labels[i:i+64,None]).squeeze(1)-torch.logsumexp(z,dim=-1)).tolist())
            err=[abs(x-y) for x,y in zip(old,vals)]
            valid=len(vals)==len(old) and statistics.mean(err)<0.15 and max(err)<1.0
            all_integrity=all_integrity and valid
            records.append({"request_id":t["request_id"],"sampled_tokens":len(comp),"prompt_tokens":len(prompt),
                            "mean_abs_difference":statistics.mean(err),"max_abs_difference":max(err),
                            "old_logprobs":old,"reference_logprobs":vals,"pass":valid,
                            "native_parse_error":t["parse_error"],"finish_reason":t["finish_reason"]})
            del x,labels,logits
        checks.append({"task_id":ep["task_id"],"trial":ep["trial"],"turns":records})
    if len(checks)!=8 or len(group_rewards)!=2 or any(len(r)!=4 for r in group_rewards.values()):
        raise ValueError("GRPO pilot requires two complete groups of four episodes")
    groups=[]
    for tid,r in group_rewards.items():
        if any(v is None for v in r):
            groups.append({"task_id":tid,"rewards":r,"advantage":None,"reason":"待判定，不可把 unknown 当零"})
        else:
            mu=statistics.mean(r);sigma=statistics.pstdev(r)
            groups.append({"task_id":tid,"rewards":r,"reward_std":sigma,
                          "advantage":[(x-mu)/(sigma+1e-8) for x in r],"zero_variance":sigma<1e-8})
    # 仅数值/梯度单测：不依赖未批准的语义奖励，不更新真实模型参数。
    old=torch.tensor([-2.,-2.,-2.,-2.]);new=old.clone().requires_grad_(True)
    adv=torch.tensor([1.,1.,-1.,-1.]);ratio=(new-old).exp()
    loss=-torch.minimum(ratio*adv,ratio.clamp(0.8,1.2)*adv).mean()
    loss.backward()
    gradient_pass=bool(torch.allclose(new.grad,torch.tensor([-.25,-.25,.25,.25])))
    summary={"version":"CARL-GRPO-IO-smoke-v1","reference":"冻结 SFT adapter；不使用裸 Base 充当 reference",
             "training_performed":False,"training_approved":False,"numerical_gradient_test":gradient_pass,
             "old_reference_logprob_consistency":all_integrity,"groups":groups,"episodes":checks}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print("GRPO I/O SMOKE:",all_integrity,"gradient formula:",gradient_pass,"no optimizer update; saved",a.output,flush=True)
    if not all_integrity or not gradient_pass:raise RuntimeError("logprob/GRPO 数值校验未通过")
if __name__=="__main__":main()
