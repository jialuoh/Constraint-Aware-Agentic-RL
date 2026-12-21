import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor
from peft import PeftModel
from unittest.mock import patch

from carl_grpo_core_v1 import read, sha, adapter_signature
from train_carl_grpo_update_v1 import load_groups, completion_logprobs

root = Path("results/grpo/v1/pilot_D/round_001")
ck = root / "checkpoint"
m = read(root / "round_manifest.json")
report = read(ck / "update_report.json")

assert sha(root / "round_manifest.json") == report["manifest_sha256"]
assert adapter_signature(m["actor"]) == m["actor_signature"]
assert m["actor_signature"] == m["reference_signature"]

groups = load_groups(m, m["max_context"])
turns = {
    t["request_id"]: t
    for group in groups
    for ep in group
    for t in ep["turns"]
}

refs = {
    x["request_id"]: x["reference_logprobs"]
    for x in read(ck / "reference_logprobs.json")
}

audit = read(ck / "old_logprob_audit.json")

def stats(a, b):
    d = torch.as_tensor(a).float() - torch.as_tensor(b).float()
    assert torch.isfinite(d).all()
    return {
        "mae": d.abs().mean().item(),
        "max": d.abs().max().item()
    }

print("========== 全量概率审计 ==========", flush=True)

all_old = []
all_ref = []

for rid, t in turns.items():
    assert len(t["old_logprobs"]) == len(refs[rid])
    all_old.extend(t["old_logprobs"])
    all_ref.extend(refs[rid])

overall = stats(all_old, all_ref)
print("请求数量:", len(turns))
print("真实采样 token 数量:", len(all_old))
print("Old vs Reference:", overall)

worst_max = max(audit, key=lambda x: x["max_abs_diff"])
worst_mean = max(audit, key=lambda x: x["mean_abs_diff"])
control = min(audit, key=lambda x: x["mean_abs_diff"])

selected = list(dict.fromkeys(
    x["request_id"] for x in [worst_max, worst_mean, control]
))

print("\n========== 加载原始 SFT ==========", flush=True)

tok = AutoTokenizer.from_pretrained(
    m["model"], local_files_only=True
)

base = AutoModelForCausalLM.from_pretrained(
    m["model"],
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    attn_implementation="sdpa"
).to("cuda")

model = PeftModel.from_pretrained(
    base, m["actor"], is_trainable=False
)
model.eval()

eos = list({
    tok.eos_token_id,
    tok.convert_tokens_to_ids("<|im_end|>"),
    tok.convert_tokens_to_ids("<|endoftext|>")
} - {None})

class Replay(LogitsProcessor):
    def __init__(self, tokens):
        self.tokens = tokens
        self.logprobs = []

    def __call__(self, input_ids, scores):
        token = self.tokens[len(self.logprobs)]
        lp = torch.log_softmax(scores[0].float(), dim=-1)
        self.logprobs.append(lp[token].item())

        forced = torch.full_like(scores, float("-inf"))
        forced[:, token] = 0
        return forced

results = []

for rid in selected:
    t = turns[rid]
    n = min(len(t["completion_ids"]), 128)
    comp = t["completion_ids"][:n]
    old = t["old_logprobs"][:n]

    print("\n审计请求:", rid, "复现 tokens:", n, flush=True)

    with torch.inference_mode():
        full = completion_logprobs(model, t, "cuda").cpu()[:n]

        probe = Replay(comp)
        processors = []
        original = base._get_logits_processor

        def build_processors(*args, **kwargs):
            items = original(*args, **kwargs)
            processors.extend(type(p).__name__ for p in items)
            items.append(probe)
            return items

        x = torch.tensor([t["prompt_ids"]], device="cuda")

        with patch.object(
            base, "_get_logits_processor",
            side_effect=build_processors
        ):
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=n,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                min_p=None,
                repetition_penalty=1.0,
                eos_token_id=eos,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=True
            )

        assert y.sequences[0, x.shape[1]:].tolist() == comp

        raw = [
            torch.log_softmax(z[0].float(), dim=-1)[token].item()
            for z, token in zip(y.logits, comp)
        ]

        row = {
            "request_id": rid,
            "replayed_tokens": n,
            "logits_processors": processors,
            "full_vs_old": stats(full, old),
            "cache_vs_old": stats(probe.logprobs, old),
            "cache_vs_full": stats(probe.logprobs, full),
            "processed_vs_raw": stats(probe.logprobs, raw)
        }

        results.append(row)
        print(json.dumps(row, indent=2), flush=True)
        del y, x

output = root.parent / "logprob_replay_audit_v1.json"
output.write_text(
    json.dumps(
        {"overall": overall, "requests": results,
         "training_performed": False},
        indent=2
    ),
    encoding="utf-8"
)

print("\nAUDIT COMPLETE:", output)
print("未调用 API，未更新模型参数。")
