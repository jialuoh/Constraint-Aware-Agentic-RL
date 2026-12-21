#!/usr/bin/env python3
"""单卡 HF 推理服务：原生 Qwen3 模板、固定策略提示、真实生成 token 记录。
仅绑定 127.0.0.1；不联网，不替代理修正工具调用。
"""
import argparse, copy, hashlib, json, os, re, time, traceback, uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def parse_completion(text):
    # Qwen3-Instruct-2507 使用原生 <tool_call> JSON。
    # 解析错误原样作为文本返回，并单独记录错误；绝不猜测参数或合成调用。
    matches=list(re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>",text,re.S))
    if not matches:
        return text,[],bool("<tool_call>" in text or "</tool_call>" in text)
    calls=[]
    for match in matches:
        try:
            obj=json.loads(match.group(1))
            if not isinstance(obj,dict) or not isinstance(obj.get("name"),str) or not isinstance(obj.get("arguments"),dict):
                raise ValueError("bad native tool call")
        except (ValueError,TypeError):
            return text,[],True
        calls.append({"id":"call_"+uuid.uuid4().hex[:24],"type":"function",
                      "function":{"name":obj["name"],"arguments":json.dumps(obj["arguments"],ensure_ascii=False)}})
    visible=re.sub(r"<tool_call>\s*.*?\s*</tool_call>","",text,flags=re.S).strip()
    if "<tool_call>" in visible or "</tool_call>" in visible:return text,[],True
    return visible or None,calls,False

def canonical_messages(messages, profile):
    out=[{"role":"system","content":profile["system_prompt"]}]
    for raw in messages:
        role=raw.get("role")
        if role=="system":continue
        if role not in {"user","assistant","tool"}:raise ValueError("unexpected role "+str(role))
        m={k:copy.deepcopy(v) for k,v in raw.items() if k in {"role","content","tool_calls","tool_call_id","name"}}
        if m.get("content") is None:m["content"]=""
        if not isinstance(m["content"],str):raise ValueError("non-text content")
        for tc in m.get("tool_calls") or []:
            fn=tc["function"]; a=fn["arguments"]
            fn["arguments"]=json.loads(a) if isinstance(a,str) else a
            if not isinstance(fn["arguments"],dict):raise ValueError("invalid historical arguments")
        out.append(m)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True);p.add_argument("--adapter")
    p.add_argument("--profile",required=True,type=Path);p.add_argument("--port",type=int,default=8765)
    p.add_argument("--max-context",type=int,default=16384);p.add_argument("--max-new-tokens",type=int,default=1024)
    p.add_argument("--capture",required=True,type=Path);a=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError("BF16 CUDA required")
    profile=read(a.profile)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=False,
                 torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda")
    if a.adapter:model=PeftModel.from_pretrained(model,a.adapter,is_trainable=False)
    model.eval();model.config.use_cache=True
    torch.manual_seed(42)
    a.capture.parent.mkdir(parents=True,exist_ok=True)
    for tag in ("<|im_end|>","<|endoftext|>"):
        if tok.convert_tokens_to_ids(tag) is None:raise ValueError("缺少 Qwen 终止 token")
    eos=list({tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>"),tok.convert_tokens_to_ids("<|endoftext|>")}-{None})
    expected={x["function"]["name"] for x in profile["tools"]}
    class Handler(BaseHTTPRequestHandler):
        def respond(self,obj,status=200):
            b=json.dumps(obj,ensure_ascii=False).encode()
            self.send_response(status);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(b)));self.end_headers();self.wfile.write(b)
        def log_message(self,fmt,*args):
            print("HTTP",fmt%args,flush=True)
        def do_GET(self):
            if self.path=="/health":self.respond({"ready":True,"model":"carl-local","adapter":a.adapter})
            elif self.path.endswith("/models"):self.respond({"object":"list","data":[{"id":"carl-local","object":"model","owned_by":"local"}]})
            else:self.respond({"error":{"message":"not found"}},404)
        def do_POST(self):
            try:
                if not self.path.endswith("/chat/completions"):return self.respond({"error":{"message":"not found"}},404)
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if body.get("stream"):raise ValueError("stream not supported")
                if body.get("model") not in {"carl-local","openai/carl-local"}:raise ValueError("unexpected model")
                supplied={z["function"]["name"] for z in body.get("tools") or []}
                if supplied!=expected:raise ValueError("Tau2 tool set differs from SFT profile")
                messages=canonical_messages(body["messages"],profile)
                ids=tok.apply_chat_template(messages,tools=profile["tools"],tokenize=True,add_generation_prompt=True)
                n=min(a.max_new_tokens,int(body.get("max_tokens") or a.max_new_tokens))
                if len(ids)+n>a.max_context:raise ValueError(f"context overflow: {len(ids)}+{n}; no truncation")
                temp=float(body.get("temperature") or 0)
                # Greedy for A/B, pure categorical (T=1, no top-k/p) for pilot logprob fidelity.
                if temp not in (0.,1.):raise ValueError("temperature must be 0 or 1")
                sample=temp==1.
                if sample:
                    if body.get("seed") is None:raise ValueError("采样必须明确传 seed")
                    material=json.dumps([int(body["seed"]),ids],separators=(",",":")).encode()
                    torch.manual_seed(int.from_bytes(hashlib.sha256(material).digest()[:8],"big")%(2**63-1))
                x=torch.tensor([ids],device="cuda",dtype=torch.long)
                kwargs=dict(max_new_tokens=n,do_sample=sample,eos_token_id=eos,
                            pad_token_id=tok.pad_token_id or tok.eos_token_id,use_cache=True,
                            return_dict_in_generate=True,output_scores=sample)
                if sample:kwargs.update(temperature=1.,top_p=1.,top_k=0,min_p=None,repetition_penalty=1.)
                start=time.monotonic()
                with torch.inference_mode():
                    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),**kwargs)
                    completion=y.sequences[0,len(ids):].tolist()
                    logps=[float(torch.log_softmax(s[0].float(),dim=-1)[t].item()) for s,t in zip(y.scores,completion)] if sample else None
                if not completion:raise RuntimeError("no generated tokens")
                text=tok.decode(completion,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                # Remove only generated terminal special tokens; keep native tool markers.
                usable=list(completion)
                while usable and usable[-1] in eos:usable.pop()
                text=tok.decode(usable,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                content,calls,bad=parse_completion(text)
                rid="chatcmpl-"+uuid.uuid4().hex
                record={"request_id":rid,"prompt_ids":ids if sample else None,"completion_ids":completion if sample else None,
                        "old_logprobs":logps,"seed":body.get("seed"),"prompt_tokens":len(ids),"completion_tokens":len(completion),
                        "raw_text":text,"parsed_tool_calls":calls,"parse_error":bad,"sample":sample,
                        "finish_reason":"length" if completion[-1] not in eos else ("tool_calls" if calls else "stop"),
                        "seconds":time.monotonic()-start,"adapter":a.adapter}
                with a.capture.open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False)+"\n")
                print("generation",rid,"prompt",len(ids),"completion",len(completion),"tools",len(calls),"parse_error",bad,"s",round(record["seconds"],2),flush=True)
                msg={"role":"assistant","content":content}
                if calls:msg["tool_calls"]=calls
                self.respond({"id":rid,"object":"chat.completion","created":int(time.time()),"model":"carl-local",
                    "choices":[{"index":0,"message":msg,"finish_reason":record["finish_reason"]}],
                    "usage":{"prompt_tokens":len(ids),"completion_tokens":len(completion),"total_tokens":len(ids)+len(completion)}})
                del x,y
            except Exception as e:
                traceback.print_exc()
                with a.capture.open("a",encoding="utf-8") as f:f.write(json.dumps({"server_error":str(e)},ensure_ascii=False)+"\n")
                try:self.respond({"error":{"message":str(e),"type":"server_error"}},500)
                except BrokenPipeError:pass
    print("LOCAL POLICY READY",flush=True)
    HTTPServer(("127.0.0.1",a.port),Handler).serve_forever()
if __name__=="__main__":main()
