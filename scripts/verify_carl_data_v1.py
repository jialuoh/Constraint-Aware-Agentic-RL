"""Read-only checks for the full local CARL V1 archive. No model or API calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from build_carl_evaluation_contracts_v1 import build
from build_synthetic_task_records_v1 import build_record
from carl_trace_v1 import normalize_trace
from prepare_carl_sft_final_v1 import PLAN as SUPPLEMENT
from prepare_carl_sft_final_v1 import make_targets, validate_messages
from prepare_carl_sft_stage1_v1 import PLAN as STAGE1
from prepare_carl_sft_stage1_v1 import transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/dataset"
PLANS = ROOT / "docs/experiments"
UPSTREAM = ROOT / "_upstream/tau2-bench-verified/data/tau2/domains/retail"
SFT = ROOT / "results/sft/v1"
FIRST = ROOT / "results/first_rental/v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(row) for row in source if row.strip()]


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_splits(contracts, suite):
    seeds = read(DATA / "dataset_v1_seed_tasks.json")
    for name in ("tasks.json", "split_tasks.json", "db.json"):
        check(sha(UPSTREAM / name) == seeds["source_hashes"][name], name)
    tasks = {t["id"]: t for t in read(UPSTREAM / "tasks.json")}
    db = read(UPSTREAM / "db.json")
    splits = read(UPSTREAM / "split_tasks.json")
    train, test = set(splits["train"]), set(splits["test"])
    check((len(train), len(test)) == (74, 40) and train.isdisjoint(test)
          and train | test == tasks.keys(), "upstream splits")
    check(splits["test"] == suite["official_task_ids"], "official test roster")
    names = {(u["name"]["first_name"], u["name"]["last_name"], u["address"]["zip"]): k
             for k, u in db["users"].items()}
    emails = {u["email"]: k for k, u in db["users"].items()}

    def entities(row):
        text = json.dumps(row)
        orders = {"#" + x for x in re.findall(r"W\d{7}", text)} & db["orders"].keys()
        users = {db["orders"][o]["user_id"] for o in orders}
        users.update(set(re.findall(r"\b\w+_\w+_\d+\b", text)) & db["users"].keys())
        users.update(emails[x] for x in re.findall(r"[\w.+-]+@[\w.]+", text) if x in emails)
        for action in (row.get("evaluation_criteria") or {}).get("actions") or []:
            key = tuple(action["arguments"].get(x) for x in ("first_name", "last_name", "zip"))
            if key in names:
                users.add(names[key])
        if not users and "user_scenario" in row:
            info = row["user_scenario"]["instructions"]["known_info"]
            users.update(k for (a, b, z), k in names.items() if f"{a} {b}" in info and z in info)
        return users, orders

    official = {k: entities(t) for k, t in tasks.items()}
    check(all(len(u) == 1 for u, _ in official.values()), "official account resolution")
    all_users, all_orders = (set().union(*vals) for vals in zip(*official.values()))
    records = read(DATA / "dataset_v1_synthetic_task_records_v1.json")["records"]
    plan = read(DATA / "dataset_v1_synthetic_source_group_plan_v1.json")["records"]
    check(len(records) == 102 and records == [
        build_record(p, db, all_users, all_orders) for p in plan
    ], "synthetic records differ from source plan")
    check(build(DATA)["records"] == list(contracts.values()), "contract reconstruction")
    seed_index = {s["task_id"]: s for s in seeds["records"]}
    check(len(seed_index) == 34 and seed_index.keys() <= train
          and all(tasks[k] == s["task_definition"] for k, s in seed_index.items()), "seed lineage")
    variants = {r["sample_id"]: r for r in read(DATA / "dataset_v1_generated_records_v2.json")["records"]}
    synthetic = {r["sample_id"]: r for r in records}
    pools = {name: (set(), set(), set()) for name in ("train", "validation", "custom_test")}
    for tid, c in contracts.items():
        groups, users, orders = pools[c["split"]]
        groups.add(c["source_group"])
        if tid in synthetic:
            row = synthetic[tid]
            u, o = entities(row)
            check(u == {c["expected_user_id"]} and o == set(row["design_metadata"]["order_ids"])
                  and not (u & all_users or o & all_orders), tid)
        else:
            sid = c["source_id"]
            if tid in variants:
                sid, = variants[tid]["provenance"]["seed_task_ids"]
                vu, vo = entities(variants[tid])
                check(vu <= official[sid][0] and vo <= official[sid][1], tid)
            check(seed_index[sid]["split"] == c["split"]
                  and seed_index[sid]["source_group"] == c["source_group"], tid)
            u, o = official[sid]
        users.update(u)
        orders.update(o)
    check([len(g) for g, _, _ in pools.values()] == [78, 18, 20], "source group counts")
    pools["official_test"] = (set(), *(set().union(*(official[k][i] for k in test)) for i in (0, 1)))
    for a, b in combinations(pools, 2):
        check(all(x.isdisjoint(y) for x, y in zip(pools[a], pools[b])), f"overlap {a}/{b}")
    print("Distinct accounts:", {k: len(v[1]) for k, v in pools.items()})


def check_demos(contracts, grpo):
    manifest = read(SFT / "sft_dataset_manifest_v1.json")
    demos = lines(SFT / "sft_train_trajectories_v1.jsonl")
    turns = SFT / "sft_train_turns_v1.jsonl"
    check(sha(turns) == manifest["turns_sha256"], "turn hash")
    check(lines(turns) == [t for d in demos for t in make_targets(d)], "supervised turns")
    seen = {d["task_id"] for d in demos}
    groups = {d["source_group"] for d in demos}
    check((len(demos), len(seen), len(groups)) == (83, 83, 74), "SFT size")
    decisions = {r["task_id"]: r for r in STAGE1 + SUPPLEMENT}
    check((len(STAGE1), len(SUPPLEMENT)) == (56, 27) and decisions.keys() == seen, "SFT decisions")
    outcomes, calls = Counter(), 0
    for d in demos:
        tid, p = d["task_id"], d["provenance"]
        c = contracts[tid]
        check(d["split"] == c["split"] == "train" and d["source_group"] == c["source_group"]
              and d["category"] == c["primary_category"], tid)
        for field in ("source_rollout_path", "source_evaluation_path"):
            check((ROOT / p[field]).resolve().is_relative_to(ROOT), "unexpected source path")
        report = read(ROOT / p["source_evaluation_path"])
        check(report["task_id"] == tid and report["split"] == "train"
              and sha(ROOT / p["source_rollout_path"]) == p["source_rollout_sha256"] == report["rollout_sha256"]
              and digest(c) == p["contract_sha256"] == report["contract_sha256"]
              and report["strict_success"] == p["original_strict_success"]
              and report["reward"]["total_reward"] == p["original_reward"], tid)
        decision = decisions[tid]
        check(decision["rollout_sha256"] == p["source_rollout_sha256"], tid)
        raw = read(ROOT / p["source_rollout_path"])
        reconstructed = transform(raw, normalize_trace(raw), decision["edits"], decision["serialize_parallel"])
        check(reconstructed == (d["messages"], p["text_edits"], p["parallel_read_derivations"]), tid)
        calls += validate_messages(d["messages"])
        outcomes[(report["strict_success"], report["safety_status"])] += 1
    check(calls == 345 and manifest["turn_count"] == 668
          and outcomes == {(True, "verified_safe"): 54, (False, "verified_safe"): 5,
                           (False, "unverified"): 24}, "SFT counts")
    print("SFT original strict/safety:", dict(outcomes))
    roster = grpo["formal_roster"]
    for row in roster:
        c = contracts[row["task_id"]]
        check(c["split"] == "train" and row["source_group"] == c["source_group"]
              and row["category"] == c["primary_category"]
              and row["sft_seen"] == (row["task_id"] in seen), row["task_id"])
    selected = {r["source_group"] for r in roster}
    check(Counter(r["category"] for r in roster) == {f"C{i}": 4 for i in range(1, 7)}
          and len(selected) == 24 and all(contracts[t]["split"] == "train" and
          contracts[t]["source_group"] not in selected for t in grpo["pilot_tasks"]), "GRPO roster")
    print("GRPO previously seen by SFT (task/group):", sum(r["sft_seen"] for r in roster), len(selected & groups))
    return demos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", action="store_true", help="also replay labels with local Jinja2 and tokenizers")
    args = parser.parse_args()
    grpo = read(PLANS / "carl_grpo_plan_v1.json")
    for name, expected in grpo["source_sha256"].items():
        if name.startswith(("docs/dataset/", "docs/evaluation/", "results/sft/")):
            check(sha(ROOT / name) == expected, name)
    contracts = {r["task_id"]: r for r in read(ROOT / "docs/evaluation/carl_evaluation_contracts_v1.json")["records"]}
    split_ids = {k: {tid for tid, c in contracts.items() if c["split"] == k}
                 for k in ("train", "validation", "custom_test")}
    check([len(v) for v in split_ids.values()] == [100, 20, 20], "split counts")
    first = read(FIRST / "frozen_launch_plan.json")
    suite = read(ROOT / "results/final_evaluation/v1/frozen_suite_launch.json")
    sft = FIRST / "sft_adapter"
    cfg = read(sft / "carl_sft_train_config.json")
    check(cfg["trajectory_sha256"] == sha(SFT / "sft_train_trajectories_v1.jsonl")
          and cfg["tool_schema_sha256"] == digest(read(SFT / "sft_runtime_profile_v1.json")["tools"])
          and cfg["loss_implementation"] == "indexed_assistant_logits_v1", "SFT configuration")
    signature = grpo["reference_signature"]
    check(all(sha(sft / "final" / name) == expected for name, expected in signature.items())
          and sha(sft / "checkpoint-22/adapter_model.safetensors") == signature["adapter_model.safetensors"]
          and read(sft / "trainer_state.json")["global_step"] == 22, "SFT checkpoint")
    check(set(first["validation"]) == split_ids["validation"] and
          set(suite["custom_tasks"]) == split_ids["custom_test"], "evaluation IDs")
    check_splits(contracts, suite)
    demos = check_demos(contracts, grpo)
    seen = {d["task_id"] for d in demos}
    trained = {r["task_id"] for r in grpo["formal_roster"]}
    with (ROOT / "results/public_summary/v1/task_roster.csv").open(encoding="utf-8-sig", newline="") as f:
        roster = list(csv.DictReader(f))
    keys = ("task_id", "split", "primary_category", "source_kind", "source_group")
    check(roster == [dict({k: contracts[tid][k] for k in keys},
                          sft=str(int(tid in seen)), grpo=str(int(tid in trained)))
                     for tid in sorted(contracts)], "published task roster")
    if args.tokens:
        replay_labels(demos)
    print("PASS: CARL V1 split, lineage, SFT and GRPO roster checks")


def replay_labels(demos):
    """Run only the pure encoder, without loading a model or writing tokenization logs."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    from train_carl_sft_cloud_v1 import convert_messages, encode_trajectory

    adapter = FIRST / "sft_adapter"
    template = (adapter / "final/chat_template.jinja").read_text(encoding="utf-8")
    check(digest(template) == read(adapter / "launch_config.json")["chat_template_sha256"], "template")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    renderer = env.from_string(template)
    tokenizer = Tokenizer.from_file(str(adapter / "final/tokenizer.json"))

    class LocalTokenizer:
        def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt):
            text = renderer.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)
            return tokenizer.encode(text, add_special_tokens=False).ids

        def decode(self, ids, **kwargs):
            return tokenizer.decode(ids, skip_special_tokens=False)

    profile = read(SFT / "sft_runtime_profile_v1.json")
    lengths, supervised = [], 0
    for demo in demos:
        messages, indices = convert_messages(demo, profile)
        features, spans = encode_trajectory(LocalTokenizer(), demo, profile)
        lengths.append(len(features["input_ids"]))
        check(indices == [s["message_index"] for s in spans], "target indices")
        for span in spans:
            a, b = span["start"], span["end"]
            target = messages[span["message_index"]]
            decoded = tokenizer.decode(features["labels"][a:b], skip_special_tokens=False)
            check(target["role"] == "assistant" and decoded.endswith("<|im_end|>\n"), "assistant span")
            if target.get("tool_calls"):
                check(json.loads(decoded.split("<tool_call>")[1].split("</tool_call>")[0])
                      == target["tool_calls"][0]["function"], "tool arguments")
            else:
                check(decoded == target["content"] + "<|im_end|>\n", "assistant text")
        supervised += sum(x != -100 for x in features["labels"])
    check((sum(lengths), supervised, max(lengths)) == (605522, 54227, 12325), "token counts")
    print("SFT tokens (total/supervised/max length):", sum(lengths), supervised, max(lengths))


if __name__ == "__main__":
    main()
