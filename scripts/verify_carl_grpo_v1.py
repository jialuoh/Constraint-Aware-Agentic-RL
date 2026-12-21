"""Read-only CPU checks of the public GRPO tables and private training evidence.

Run from the project root with Python >=3.11. Never extract tar members to
disk, execute archived code, load model weights, or deserialize optimizer.pt.
"""
import argparse
import csv
import hashlib
import json
import math
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean

from carl_grpo_core_v1 import adapter_signature, read, score_pair, sha, verify_alignment
from carl_grpo_supplement_core_v1 import group_receipt


PUBLIC = Path("results/public_summary/v1")
ROOT = Path("results/grpo/v1")
PLAN = Path("docs/experiments/carl_grpo_plan_v1.json")
EXT = PLAN.with_name("carl_grpo_third_rental_plan_v1.json")
ORIGINAL = Path("results/first_rental/v1/sft_adapter/final")
RUNS = {"C_seed1": "formal_C", "D_seed1": "formal_D",
        "C_seed2": "formal_C_seed2", "D_seed2": "formal_D_seed2", "E_seed1": "formal_E_seed1"}


def check(ok, label):
    if not ok:
        raise ValueError(f"GRPO audit failed: {label}")


def table(name, keys):
    with (PUBLIC / f"training_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(row[k] for k in keys): row for row in rows}
    check(len(data) == len(rows), f"{name}: duplicate rows")
    return data


def compare(row, **expected):
    for key, value in expected.items():
        if isinstance(value, float):
            ok = math.isclose(float(row[key]), value, rel_tol=0, abs_tol=5.01e-7)
        else:
            ok = row[key] == str(value)
        check(ok, f"{row['model']} {key}: {row[key]} vs {value}")


def public_tables():
    metrics = table("metrics", ["model"])
    rounds = table("rounds", ["model", "round"])
    epochs = table("update_epochs", ["model", "round", "ppo_epoch"])
    check(len(metrics) == 5 and len(rounds) == 60 and len(epochs) == 96, "table lengths")
    for tag in RUNS:
        rows = [rounds[tag, str(i)] for i in range(1, 13)]
        updated = [r for r in rows if r["updated"] == "True"]
        steps = [epochs[tag, r["round"], str(j)] for r in updated for j in (1, 2)]
        for r in rows:
            check(0 <= int(r["informative"]) <= int(r["accepted"]) <= 2, r)
            compare(r, updated=int(r["informative"]) > 0)
        for i, e in enumerate(steps, 1):
            compare(e, optimizer_steps_total=i, step_performed=True)
            check(0 <= float(e["clip_fraction"]) <= 1 and float(e["kl"]) >= 0
                  and float(e["grad_norm_before_clip"]) > 0 and float(e["ratio_mean"]) > 0, e)
        accepted = sum(int(r["accepted"]) for r in rows)
        used = sum(int(r["accepted"]) for r in updated)
        compare(metrics[tag,], attempts=96, accepted_groups=accepted, accepted_episodes=accepted*4,
                informative_groups=sum(int(r["informative"]) for r in rows),
                updated_rounds=len(updated), optimizer_steps=len(steps),
                mean_kl=mean(float(e["kl"]) for e in steps))
        print(tag, "accepted / in updates / steps:", accepted, used, len(steps),
              "mean KL / clip fraction / grad norm / ratio:",
              *(f"{mean(float(e[k]) for e in steps):.8f}"
                for k in ["kl", "clip_fraction", "grad_norm_before_clip", "ratio_mean"]))
    return metrics, rounds, epochs


def archive_evidence():
    # Keep only rollout metadata and messages needed for alignment, never DB snapshots.
    files = {}
    names = {"round_complete.json", "round_manifest.json", "run_summary.json",
             "episode_summary.json", "policy_capture.jsonl", "rollout.json", "evaluation_v1_3.json",
             "reference_logprobs.json", "old_logprob_audit.json", "update_report.json",
             "logprob_replay_audit_v1.json"}
    with tarfile.open("CARL_second_rental_analysis_v1.tar.gz", "r|gz", bufsize=2**20) as tar:
        for item in tar:
            if item.isfile() and item.name.startswith("results/grpo/v1/") and Path(item.name).name in names:
                data = tar.extractfile(item).read()
                check(item.name not in files, item.name)
                if item.name.endswith("/rollout.json"):
                    record = json.loads(data)
                    record.pop("initial_db_snapshot")
                    record.pop("final_db_snapshot")
                    files[item.name] = (record, hashlib.sha256(data).hexdigest())
                else:
                    files[item.name] = data
    return files


def evidence(files, path, digest=None):
    value = files[path.as_posix()] if files is not None else path.read_bytes()
    if isinstance(value, tuple):
        record, actual = value
    else:
        actual = hashlib.sha256(value).hexdigest()
        record = ([json.loads(line) for line in value.splitlines() if line.strip()]
                  if path.suffix == ".jsonl" else json.loads(value))
    if digest is not None:
        check(digest == actual, f"{path} SHA256")
    return record


def episode(files, folder, ep, manifest, seed):
    check(evidence(files, folder / "episode_summary.json") == ep and ep["seed"] == seed
          and ep["actor_signature"] == manifest["actor_signature"], folder)
    captures = evidence(files, folder / "policy_capture.jsonl", ep.get("capture_sha256"))
    if ep["reason"] == "context_budget_exhausted":
        check(not ep["admitted"] and any("context overflow" in r.get("server_error", "")
                                         for r in captures), folder)
        return []
    rollout = evidence(files, folder / "rollout.json", ep["rollout_sha256"])
    report = evidence(files, folder / "evaluation_v1_3.json", ep["evaluation_sha256"])
    check(report["rollout_sha256"] == ep["rollout_sha256"] and rollout["dataset_split"] == "train"
          and report["task_id"] == rollout["task_id"] == ep["task_id"] and rollout["seed"] == seed
          and rollout["temperature"] == 1 and report["evaluator_revision"] == "CARL-evaluator-v1.3"
          and rollout["simulation_run"]["termination_reason"].lower() == ep["termination"], folder)
    check(score_pair(report, ep["termination"]) == (ep["reward_c"], ep["reward_d"], ep["reason"])
          and ep["admitted"] == (ep["reason"] is None), folder)
    verify_alignment(captures, rollout)
    for t in captures:
        p, c, old = t["prompt_ids"], t["completion_ids"], t["old_logprobs"]
        check(t["seed"] == seed and t["adapter"] == manifest["actor"] and t["sample"] is True
              and len(p) == t["prompt_tokens"] > 0 and len(p)+len(c) <= 16384
              and 0 < len(c) == len(old) == t["completion_tokens"] <= 1024
              and all(type(i) is int and i >= 0 for i in p+c)
              and all(math.isfinite(v) and v <= 1e-5 for v in old), folder)
    check(len(captures) == ep["generation_turns"]
          and sum(t["completion_tokens"] for t in captures) == ep["generated_tokens"], folder)
    return captures


def check_probs(files, ck, turns, pilot):
    refs = evidence(files, ck / "reference_logprobs.json")
    audits = evidence(files, ck / "old_logprob_audit.json")
    check(len(refs) == len(audits) == len(turns), ck)
    diffs, pilot_diff = [], []
    for t, ref, a in zip(turns, refs, audits):
        n = t["completion_tokens"]
        logs = ref["reference_logprobs"]
        check(ref["request_id"] == a["request_id"] == t["request_id"]
              and len(logs) == n and all(math.isfinite(v) and v <= 1e-5 for v in logs), ck)
        check(0 <= a["mean_abs_diff"] < .15 and 0 <= a["max_abs_diff"] < 1, ck)
        diffs.append((n, a["mean_abs_diff"], a["max_abs_diff"]))
        if pilot:
            pilot_diff.extend(abs(x-y) for x, y in zip(t["old_logprobs"], logs))
    if pilot:
        probe = evidence(files, ck.parents[1] / "logprob_replay_audit_v1.json")
        check(abs(mean(pilot_diff)-probe["overall"]["mae"]) < 1e-7
              and abs(max(pilot_diff)-probe["overall"]["max"]) < 1e-7, "pilot old vs ref")
        selected = probe["requests"]
        check(len(selected) == 3 and all(q["cache_vs_old"]["max"] == 0 and not q["logits_processors"]
              and q["request_id"] in {t["request_id"] for t in turns} for q in selected), "pilot cache")
        print("Pilot tokens / old vs ref MAE / max / cache probe tokens:", len(pilot_diff),
              mean(pilot_diff), max(pilot_diff), sum(q["replayed_tokens"] for q in selected))
    return diffs


def audit_run(tag, name, files, plan, ext, tables, expected_files):
    metrics, rounds, epochs = tables
    root = ROOT / name
    s = evidence(files, root / "run_summary.json", ext["historical_summary_sha256"].get(name))
    pilot = name == "pilot_D"
    tasks = plan["pilot_tasks"] if pilot else [x["task_id"] for x in plan["formal_roster"]]
    master = plan["seed"] if files is not None else next(r["master_seed"] for r in ext["runs"] if r["name"] == name)
    base = master if pilot else master+10000
    actor = plan["reference_signature"]
    optimizer = None
    check(s["run"] == name and s["completed"] and s["plan_sha256"] == sha(PLAN)
          and len(s["rounds"])*2 == len(tasks) and s["arm"] == tag[0], name)
    if files is None:
        check(s["extension_plan_sha256"] == sha(EXT) and s["master_seed"] == master, name)
    steps = 0
    episodes, diffs, grad, deltas, first_clip, peaks = [], [], [], [], [], []
    for ri, r in enumerate(s["rounds"]):
        folder = root / f"round_{ri+1:03d}"
        m = evidence(files, folder / "round_manifest.json", r["manifest_sha256"])
        check(evidence(files, folder / "round_complete.json") == r and r["round"] == m["round"] == ri+1
              and r["actor_before"] == actor == m["actor_signature"]
              and m["reference_signature"] == plan["reference_signature"]
              and m["optimizer_checkpoint_sha256"] == optimizer and m["update_seed"] == base+ri
              and m["arm"] == s["arm"] and r["tasks"] == tasks[ri*2:ri*2+2]
              and [g["task_id"] for g in m["groups"]] == r["tasks"]
              and all(m[k] == plan[k] for k in ["group_size", "lr", "clip", "beta", "ppo_epochs", "max_context"]),
              folder)
        turns = []
        for j, g in enumerate(m["groups"]):
            tid = g["task_id"]
            check(group_receipt(tid, g["episodes"], m["arm"]) == g, tid)
            for ep in g["episodes"]:
                d = folder / "episodes" / tid / f"trial_{ep['trial']}"
                cap = episode(files, d, ep, m, base+ri*100+j*4+ep["trial"]-1)
                episodes.append(ep)
                if g["accepted"]:
                    turns.extend(cap)
        accepted = sum(g["accepted"] for g in m["groups"])
        informative = sum(g["accepted"] and not g["zero_variance"] for g in m["groups"])
        check(r["accepted_groups"] == accepted and r["informative_groups"] == informative
              and r["actor_updated"] == bool(informative), folder)
        if not pilot:
            compare(rounds[tag, str(ri+1)], accepted=accepted, informative=informative, updated=bool(informative))
        if not informative:
            check(not r["checkpoint"] and r["actor_after"] == actor, folder)
            continue
        ck = folder / "checkpoint"
        u = evidence(files, ck / "update_report.json")
        check(u == r["update"] and u["manifest_sha256"] == r["manifest_sha256"]
              and u["reference_unchanged"] and u["reference"] == plan["reference_signature"]
              and u["actor_before"] == actor and u["actor_after"] == r["actor_after"] != actor
              and u["trainable_parameters"] == 33030144 and u["max_actor_parameter_delta"] > 0
              and u["accepted_episodes"] == 4*accepted and len(u["epochs"]) == 2
              and u["optimizer_sha256"] == r["optimizer_sha256"], ck)
        actor, optimizer = u["actor_after"], u["optimizer_sha256"]
        if files is not None:
            for key, digest in actor.items():
                expected_files[(ck / "adapter" / key).as_posix()] = digest
            expected_files[(ck / "optimizer.pt").as_posix()] = optimizer
        deltas.append(u["max_actor_parameter_delta"])
        diffs.extend(check_probs(files, ck, turns, pilot))
        for idx, e in enumerate(u["epochs"], 1):
            steps += 1
            check(e["optimizer_steps_total"] == steps and e["step_performed"] and e["ppo_epoch"] == idx
                  and e["assistant_turns"] == len({t["request_id"] for t in turns}) == len(turns)
                  and e["assistant_tokens"] == sum(t["completion_tokens"] for t in turns)
                  and abs(e["loss"] - e["policy_loss"] - m["beta"] * e["kl"]) < 1e-6, ck)
            if idx == 1:
                first_clip.append(e["clip_fraction"])
            grad.append(e["grad_norm_before_clip"])
            peaks.append(e["cuda_peak_reserved_gib"])
            if not pilot:
                row = epochs[tag, str(ri+1), str(idx)]
                compare(row, **{key: e[key] for key in row if key not in ("model", "round")})
    check(s["final_adapter_signature"] == actor and s["attempted_episodes"] == len(episodes), name)
    if files is None:
        check(adapter_signature(ck / "adapter") == actor, name)
    if not pilot:
        admitted = [ep for ep in episodes if ep["admitted"]]
        compare(metrics[tag,], admitted=len(admitted), optimizer_steps=steps,
                accepted_groups=s["accepted_groups"], informative_groups=s["informative_groups"],
                outcome_admitted=mean(ep["reward_c"] for ep in admitted),
                v4_admitted=mean(ep["reward_d"] for ep in admitted), peak_gpu_gib=max(peaks),
                critical_admitted=sum(ep["reward_d"] == -1 for ep in admitted),
                critical_all=sum(ep.get("safety_status") == "critical_violation" for ep in episodes))
    print(name, "exclusions:", dict(Counter(ep["reason"] for ep in episodes if not ep["admitted"])),
          "turns / tokens / MAE / worst turn MAE / max:", summarize(diffs))
    return diffs, first_clip, grad, deltas


def summarize(diffs):
    tokens = sum(n for n, _, _ in diffs)
    return len(diffs), tokens, sum(n*m for n, m, _ in diffs)/tokens, max(m for _, m, _ in diffs), max(x for _, _, x in diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--public-only", action="store_true", help="only check training_*.csv")
    modes.add_argument("--full-checkpoints", action="store_true", help="also hash second-rental checkpoint bytes (~7 GB)")
    args = parser.parse_args()
    tables = public_tables()
    if args.public_only:
        print("Public table consistency OK. No private evidence read.")
        return
    plan, ext = read(PLAN), read(EXT)
    check(sha(PLAN) == ext["parent_plan_sha256"] and adapter_signature(ORIGINAL) == plan["reference_signature"], "SFT and plan")
    for path, digest in {**plan["source_sha256"], **ext["new_source_sha256"]}.items():
        check(sha(path) == digest, path)
    files, expected = archive_evidence(), {}
    audit_run("D", "pilot_D", files, plan, ext, tables, expected)
    stats = [audit_run(tag, name, files if name in ext["historical_summary_sha256"] else None,
                       plan, ext, tables, expected) for tag, name in RUNS.items()]
    diffs, clip, grad, delta = [[x for part in parts for x in part] for parts in zip(*stats)]
    print("Formal turns / tokens / MAE / worst turn MAE / max:", summarize(diffs))
    print("First epoch clip (min / mean / max):", min(clip), mean(clip), max(clip))
    print("Grad norm range:", min(grad), max(grad), "max LoRA delta range:", min(delta), max(delta))
    if args.full_checkpoints:
        with tarfile.open("CARL_second_rental_results_v1.tar.gz", "r|gz", bufsize=2**20) as tar:
            for item in tar:
                if item.isfile() and item.name in expected:
                    digest = hashlib.file_digest(tar.extractfile(item), "sha256").hexdigest()
                    check(digest == expected.pop(item.name), item.name)
        check(not expected, f"missing {len(expected)} checkpoint files")
        print("Second-rental adapter/config/optimizer hashes OK.")
    print("GRPO evidence OK. No model replay or optimizer deserialization performed.")


if __name__ == "__main__":
    main()
