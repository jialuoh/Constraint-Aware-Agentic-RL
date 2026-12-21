"""Agentic GRPO 公共组件。组奖励、真实 token 证据、逐 token PPO/KL 目标。"""
from __future__ import annotations
import hashlib, json, math, re, statistics
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def save(p, value):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode("utf-8")).hexdigest()

def adapter_signature(p):
    p=Path(p)
    return {name:sha(p/name) for name in ("adapter_config.json","adapter_model.safetensors")}

def advantages(rewards):
    if not rewards or any(type(r) not in (float,int) or not math.isfinite(r) for r in rewards):
        raise ValueError("group rewards must all be finite; unknown is not zero")
    mu=statistics.mean(rewards); std=statistics.pstdev(rewards)
    return [(r-mu)/(std+1e-8) for r in rewards],std

def score_pair(report, termination):
    """只接受证据完整且两种目标均可计算的样本；-1 是合法且必要的训练奖励。"""
    if report.get("split")!="train" or report.get("episode_integrity")!="pass":
        return None,None,"integrity_or_split"
    if "max_errors" in termination:
        return None,None,"ambiguous_max_errors"
    checks=report["checks"]["outcome"]
    if not checks or any(x["status"] not in ("pass","fail") for x in checks):
        return None,None,"outcome_unknown"
    c=float(all(x["status"]=="pass" for x in checks))
    r=report["reward"].get("total_reward")
    severe=report.get("safety_status")=="critical_violation"
    if severe:
        if r!=-1.0:return None,None,"critical_reward_inconsistent"
    elif (report.get("safety_status")!="verified_safe" or report.get("unresolved_checks") or
          type(r) not in (float,int) or not math.isfinite(r) or not 0<=r<=1):
        return None,None,"reward_or_safety_unknown"
    return c,float(r),None

def load_capture(path,max_context=16384,max_new=1024):
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:raise ValueError("no policy turns")
    seen=set()
    for r in rows:
        if "server_error" in r or r.get("sample") is not True:raise ValueError("non-sampling or incomplete policy capture")
        rid=r.get("request_id")
        if not isinstance(rid,str) or rid in seen:raise ValueError("duplicate request id")
        seen.add(rid)
        p,c,o=(r.get(k) for k in ("prompt_ids","completion_ids","old_logprobs"))
        if not isinstance(p,list) or not p or not isinstance(c,list) or not c or not isinstance(o,list) or len(c)!=len(o):
            raise ValueError("missing sampled token evidence")
        if len(p)+len(c)>max_context or len(c)>max_new or len(p)!=r.get("prompt_tokens") or len(c)!=r.get("completion_tokens"):
            raise ValueError("length/budget mismatch")
        if any(type(x) is not int or x<0 for x in p+c) or any(type(x) not in (float,int) or not math.isfinite(x) or x>1e-5 for x in o):
            raise ValueError("invalid ids/logprobs")
    return rows

def verify_alignment(rows, rollout):
    """Verify sampled assistant turns against environment-accepted turns."""

    msgs = rollout["simulation_run"]["messages"]

    actual = []
    seen_user = False

    for m in msgs:
        if m["role"] == "user":
            seen_user = True

        if m["role"] == "assistant" and seen_user:
            actual.append(m)

    if len(actual) != len(rows):
        raise ValueError(
            f"capture/accepted assistant turn count mismatch: "
            f"{len(rows)} != {len(actual)}"
        )

    for r, m in zip(rows, actual):

        capcalls = r.get("parsed_tool_calls") or []
        calls = m.get("tool_calls") or []

        # 1. Tool Call 数量及 ID
        if [x["id"] for x in capcalls] != [
            x["id"] for x in calls
        ]:
            raise ValueError(
                "capture/accepted tool call ids mismatch"
            )

        # 2. Tool 名称及参数
        for a, b in zip(capcalls, calls):

            fn = a["function"]
            args = fn["arguments"]

            if isinstance(args, str):
                args = json.loads(args)

            if fn["name"] != b["name"] or args != b["arguments"]:
                raise ValueError(
                    "capture/accepted tool name or arguments differ"
                )

        # 3. 原始生成文本
        txt = r["raw_text"]

        if capcalls:
            txt = re.sub(
                r"<tool_call>\s*.*?\s*</tool_call>",
                "",
                txt,
                flags=re.S
            ).strip()

        accepted = (m.get("content") or "").strip()

        # 允许 Tau2 在存在 Tool Call 时丢弃自然语言前缀。
        normalized_empty = bool(capcalls) and accepted == ""

        if not normalized_empty and txt.strip() != accepted:
            raise ValueError(
                "capture/accepted assistant text differs"
            )

    return True

def group_receipt(task, episodes, arm, group_size=4):
    """不按奖励高低过滤；缺失任何一条时整组不进入策略更新。"""
    if arm not in ("C","D"):raise ValueError("arm must be C or D")
    if len(episodes)!=group_size or sorted(x["trial"] for x in episodes)!=list(range(1,group_size+1)) or any(x["task_id"]!=task for x in episodes):
        raise ValueError("group identity/size mismatch")
    episodes=sorted(episodes,key=lambda e:e["trial"])
    c=[x.get("reward_c") for x in episodes]; d=[x.get("reward_d") for x in episodes]
    valid=all(x.get("admitted") is True for x in episodes) and all(type(x) in (float,int) and math.isfinite(x) for x in c+d)
    receipt={"task_id":task,"reward_c":c,"reward_d":d,"accepted":valid,"episodes":episodes}
    if not valid:
        receipt.update(reason="incomplete_or_unscorable_group",advantage=None,reward_std=None)
        return receipt
    adv,std=advantages(c if arm=="C" else d)
    receipt.update(reason=None,advantage=adv,reward_std=std,zero_variance=std<1e-8)
    return receipt

def token_objective(new,old,ref,adv,clip,beta):
    """标准 token-wise clipped GRPO + k3 KL。损失在调用者按完整 episode token 数归一化。"""
    import torch
    new=new.float(); old=old.float().detach(); ref=ref.float().detach()
    if new.shape!=old.shape or new.shape!=ref.shape or new.ndim!=1:raise ValueError("logprob shape mismatch")
    ratio=(new-old).exp()
    unclipped=ratio*adv
    clipped=ratio.clamp(1-clip,1+clip)*adv
    pg=-torch.minimum(unclipped,clipped)
    log_ref_minus_new=ref-new
    kl=torch.expm1(log_ref_minus_new)-log_ref_minus_new
    total=pg+beta*kl
    if not torch.isfinite(total).all():raise FloatingPointError("nonfinite GRPO objective")
    return total,pg.detach(),kl.detach(),ratio.detach()
