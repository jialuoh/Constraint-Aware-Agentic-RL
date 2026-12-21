#!/usr/bin/env python3
"""CARL SFT V1：使用模型原生 chat template 和代理轮次掩码进行 LoRA SFT。
默认仅 tokenization 预检；必须显式 --train 才加载训练模型及启动 CUDA。
没有模型 API；不读取验证/测试任务作为监督数据。
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path.cwd()
DATA=ROOT/"results/sft/v1"

def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def digest(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True).encode("utf-8")).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def convert_messages(row,profile):
    out=[{"role":"system","content":profile["system_prompt"]}]
    targets=[]
    seen_user=False
    for m in row["messages"]:
        role=m["role"]
        if role=="system":
            # 不保留教师的上下文额外提示，统一为实际训练和部署共用的系统提示。
            if len(out)!=1:raise ValueError("非开头 system 消息")
            continue
        if role=="user":
            if "###STOP###" in m["content"] or "###TRANSFER###" in m["content"]:break
            seen_user=True
        n=copy.deepcopy(m)
        for tc in n.get("tool_calls",[]):
            a=tc["function"]["arguments"]
            tc["function"]["arguments"]=json.loads(a) if isinstance(a,str) else a
            if not isinstance(tc["function"]["arguments"],dict):raise ValueError("工具 arguments 非对象")
        if role=="assistant" and seen_user:
            targets.append(len(out))
        out.append(n)
    if not targets:raise ValueError("无代理监督目标")
    # 末尾用户结束话语不影响任何代理 target；保留至最后一个代理动作。
    return out[:targets[-1]+1],targets

def encode_trajectory(tokenizer,row,profile):
    messages,target_indices=convert_messages(row,profile)
    def render(ms,gen):
        ids=tokenizer.apply_chat_template(ms,tools=profile["tools"],tokenize=True,add_generation_prompt=gen)
        if not isinstance(ids,list) or not all(isinstance(i,int) for i in ids):
            raise TypeError("tokenizer chat template 必须返回单条 token ID 列表")
        return ids
    full=render(messages,False)
    labels=[-100]*len(full)
    spans=[]
    for j in target_indices:
        # 以模型真正用于下一次生成的 prompt（含 assistant 起始标记）为掩码边界。
        prefix=render(messages[:j],True)
        through=render(messages[:j+1],False)
        a,b=len(prefix),len(through)
        if a>=b or through[:a]!=prefix or full[:b]!=through:
            raise ValueError(f"{row['task_id']} 第 {j} 条消息的模板边界不满足精确前缀条件；禁止近似掩码")
        if any(x!=-100 for x in labels[a:b]):raise ValueError("代理监督跨度重叠")
        decoded=tokenizer.decode(full[a:b],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        target=messages[j]
        if target.get("tool_calls"):
            call=target["tool_calls"][0]["function"]
            if call["name"] not in decoded or any(str(key) not in decoded for key in call["arguments"]):
                raise ValueError(f"{row['task_id']} 工具名称或参数未出现在原生模板目标 token 中")
        elif target["content"].strip() not in decoded:
            raise ValueError(f"{row['task_id']} 代理文本未完整出现于原生模板目标 token 中")
        labels[a:b]=full[a:b]
        spans.append({"message_index":j,"start":a,"end":b,
                      "target_type":"tool_call" if messages[j].get("tool_calls") else "assistant_text"})
    if not spans or not any(x!=-100 for x in labels):raise ValueError("没有监督 token")
    if any(v!=-100 and v!=i for i,v in zip(full,labels)):raise ValueError("标签错位")
    return {"input_ids":full,"attention_mask":[1]*len(full),"labels":labels},spans

def load_data(tokenizer,a):
    manifest=read(DATA/"sft_dataset_manifest_v1.json")
    profile=read(DATA/"sft_runtime_profile_v1.json")
    path=DATA/"sft_train_trajectories_v1.jsonl"
    if manifest["trajectory_count"]!=83 or sha(path)!=manifest["trajectory_sha256"]:
        raise ValueError("冻结 SFT 数据文件不匹配")
    if digest(profile["tools"])!=profile["tool_schema_sha256"]:raise ValueError("工具 schema 发生变化")
    rows=[json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(rows)!=83 or len({r["task_id"] for r in rows})!=83:raise ValueError("原始轨迹数量异常")
    features=[]; auditing=[]; overflow=[]; types=Counter()
    for r in rows:
        if r["split"]!="train":raise ValueError("非训练划分")
        data,spans=encode_trajectory(tokenizer,r,profile)
        types.update(z["target_type"] for z in spans)
        L=len(data["input_ids"]); active=sum(v!=-100 for v in data["labels"])
        if L>a.max_length:overflow.append({"task_id":r["task_id"],"tokens":L})
        auditing.append({"task_id":r["task_id"],"tokens":L,"supervised_tokens":active,
                         "assistant_turns":len(spans),"category":r["category"],"spans":spans})
        features.append(data)
    if sum(types.values())!=manifest["turn_count"] or dict(types)!=manifest["turn_type_counts"]:
        raise ValueError("模板监督轮次与数据集清单不一致")
    lengths=sorted(x["tokens"] for x in auditing)
    audit={"version":"CARL-SFT-token-audit-v1","model":str(a.model),"trajectory_count":len(features),
           "turn_type_counts":dict(types),"total_tokens":sum(lengths),
           "supervised_tokens":sum(x["supervised_tokens"] for x in auditing),
           "length_min":lengths[0],"length_median":lengths[len(lengths)//2],"length_max":lengths[-1],
           "max_length":a.max_length,"overflow":overflow,
           "trajectory_sha256":manifest["trajectory_sha256"],"tool_schema_sha256":profile["tool_schema_sha256"],
           "system_prompt_sha256":digest(profile["system_prompt"]),
           "chat_template_sha256":digest(tokenizer.chat_template),"records":auditing}
    save(DATA/"sft_tokenization_audit_v1.json",audit)
    print("轨迹数:",len(features),"代理轮次:",dict(types))
    print("Token 数：",audit["total_tokens"],"；参与 loss：",audit["supervised_tokens"])
    print("序列长度 min/median/max：",lengths[0],lengths[len(lengths)//2],lengths[-1])
    print("超出当前 max_length：",len(overflow))
    if overflow:
        raise ValueError("存在超长轨迹：已保存长度审计，不静默截断，不训练。请选择合适的 max_length。")
    return features,audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,help="已下载到本地的 Instruct 模型目录，必须提供工具调用 chat template")
    p.add_argument("--max-length",type=int,default=8192)
    p.add_argument("--output-dir",type=Path,default=ROOT/"results/sft/v1/adapter")
    p.add_argument("--train",action="store_true")
    p.add_argument("--resume",action="store_true",help="仅续训本次固定配置产生的 Trainer checkpoint")
    p.add_argument("--epochs",type=float,default=2.0)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--grad-accum",type=int,default=8)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if not Path(a.model).is_dir():raise ValueError("--model 必须为已存在的本地模型目录")
    if min(a.max_length,a.grad_accum,a.rank)<=0 or a.epochs<=0 or a.lr<=0:raise ValueError("超参数无效")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False,use_fast=True)
    if not tokenizer.chat_template:raise ValueError("模型缺少原生 chat template")
    # 确认模板确实包含工具 schema 与工具调用，而不是忽略 tools 参数。
    profile=read(DATA/"sft_runtime_profile_v1.json")
    probe=tokenizer.apply_chat_template([{"role":"system","content":profile["system_prompt"]},{"role":"user","content":"Hello"}],
                       tools=profile["tools"],tokenize=False,add_generation_prompt=True)
    if not all(z["function"]["name"] in probe for z in profile["tools"]):raise ValueError("chat template 未完整载入真实工具定义")
    features,audit=load_data(tokenizer,a)
    if not a.train:
        print("TOKENIZATION PASSED: precise assistant-only labels; no model training or API calls.")
        return
    run_cfg={"model":str(Path(a.model).resolve()),"epochs":a.epochs,"lr":a.lr,"rank":a.rank,"grad_accum":a.grad_accum,
             "seed":a.seed,"max_length":a.max_length,"trajectory_sha256":audit["trajectory_sha256"],"tool_schema_sha256":audit["tool_schema_sha256"],
             "chat_template_sha256":audit["chat_template_sha256"],"loss_implementation":"indexed_assistant_logits_v1"}
    checkpoint=None
    cfg_path=a.output_dir/"launch_config.json"
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        if not a.resume or not cfg_path.is_file() or read(cfg_path)!=run_cfg:
            raise FileExistsError("非空训练目录且无匹配续训配置；禁止覆盖")
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint=get_last_checkpoint(str(a.output_dir))
        if not checkpoint:raise RuntimeError("训练尚未产生 checkpoint；检查日志，确认后另建目录")
    else:
        save(cfg_path,run_cfg)
    import torch
    from transformers import AutoModelForCausalLM,Trainer,TrainingArguments,set_seed
    from peft import LoraConfig,get_peft_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError("正式训练需要 BF16 CUDA GPU")
    set_seed(a.seed)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:raise ValueError("模型未提供 pad 或 eos")
        tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=False,
                      torch_dtype=torch.bfloat16,attn_implementation="sdpa")
    limit=getattr(model.config,"max_position_embeddings",None)
    if isinstance(limit,int) and audit["length_max"]>limit:raise ValueError("超出模型原生上下文长度")
    model.config.use_cache=False
    model.config.pad_token_id=tokenizer.pad_token_id
    config=LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none",task_type="CAUSAL_LM")
    model=get_peft_model(model,config)
    model.print_trainable_parameters()
    class Dataset(torch.utils.data.Dataset):
        def __len__(self):return len(features)
        def __getitem__(self,i):return features[i]
    def collate(batch):
        maximum=max(len(x["input_ids"]) for x in batch)
        maxpad=(maximum+7)//8*8
        out={}
        for name,pad in [("input_ids",tokenizer.pad_token_id),("attention_mask",0),("labels",-100)]:
            out[name]=torch.tensor([x[name]+[pad]*(maxpad-len(x[name])) for x in batch],dtype=torch.long)
        if out["labels"].shape[0] != 1 or out["labels"][0,0].item() != -100:
            raise ValueError("只支持 batch=1，首个 token 不参与监督")
        positions=torch.nonzero(out["labels"][0,1:] != -100,as_tuple=True)[0]
        if positions.numel()==0:
            raise ValueError("没有有效监督 token")
        out["logits_to_keep"]=positions
        return out
    def assistant_only_loss(outputs, labels, num_items_in_batch=None):
        shifted=labels[:,1:]
        targets=shifted[shifted != -100]
        logits=outputs.logits
        if logits.shape[0]!=1 or logits.shape[1]!=targets.numel():
            raise ValueError("监督位置与 logits 数量不同")
        loss=torch.nn.functional.cross_entropy(
            logits[0].float(),targets,reduction="sum")
        denominator=targets.numel() if num_items_in_batch is None else num_items_in_batch
        if isinstance(denominator,torch.Tensor):
            denominator=denominator.to(loss.device)
        return loss/denominator
    args=TrainingArguments(output_dir=str(a.output_dir),num_train_epochs=a.epochs,
      per_device_train_batch_size=1,gradient_accumulation_steps=a.grad_accum,learning_rate=a.lr,
      bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
      lr_scheduler_type="cosine",warmup_ratio=0.05,weight_decay=0.01,max_grad_norm=1.0,
      logging_steps=1,save_strategy="epoch",save_total_limit=2,report_to="none",
      optim="adamw_torch",remove_unused_columns=False,seed=a.seed,dataloader_num_workers=0)
    trainer=Trainer(model=model,args=args,train_dataset=Dataset(),data_collator=collate,
                    processing_class=tokenizer,compute_loss_func=assistant_only_loss)
    trainer.model_accepts_loss_kwargs=False
    # 用最长轨迹做一次无参数更新的前向/反向显存检查。
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    model.to("cuda")
    torch.cuda.reset_peak_memory_stats()
    longest=max(features,key=lambda x:len(x["input_ids"]))
    most_targets=max(features,key=lambda x:sum(v!=-100 for v in x["labels"]))
    checks=[longest] if longest is most_targets else [longest,most_targets]
    for example in checks:
        torch.cuda.reset_peak_memory_stats()
        trial={k:v.to("cuda") for k,v in collate([example]).items()}
        labels=trial.pop("labels")
        loss=assistant_only_loss(model(**trial),labels)
        if not torch.isfinite(loss):
            raise RuntimeError("显存预检 loss 非有限值")
        loss.backward()
        model.zero_grad(set_to_none=True)
        print("显存预检：",len(example["input_ids"]),"tokens；监督",
              trial["logits_to_keep"].numel(),
              "；peak GiB",
              round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
        del trial,labels,loss
        torch.cuda.empty_cache()
    set_seed(a.seed)
    result=trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(a.output_dir/"final"))
    tokenizer.save_pretrained(a.output_dir/"final")
    trainer.save_state()
    trainer.save_metrics("train",result.metrics)
    save(a.output_dir/"carl_sft_train_config.json",{"model":str(a.model),"seed":a.seed,"epochs":a.epochs,
      "rank":a.rank,"alpha":2*a.rank,"lr":a.lr,"grad_accum":a.grad_accum,"max_length":a.max_length,
      "trajectory_sha256":audit["trajectory_sha256"],"tool_schema_sha256":audit["tool_schema_sha256"],
      "supervised_tokens":audit["supervised_tokens"],"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
      "total_parameters":sum(p.numel() for p in model.parameters()),"validation_test_used":False,"loss_implementation":"indexed_assistant_logits_v1","peak_cuda_reserved_gib":torch.cuda.max_memory_reserved()/2**30})
    print("SFT TRAINING FINISHED:",a.output_dir/"final")
if __name__=="__main__":main()
