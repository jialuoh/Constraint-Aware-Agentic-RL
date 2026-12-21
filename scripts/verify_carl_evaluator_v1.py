"""Replay frozen CARL and native retail scoring on local records, without new judgments."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile

from carl_final_evaluation_core_v1 import check_status
from carl_grpo_core_v1 import score_pair, verify_alignment
from carl_trace_v1 import ROOT, UPSTREAM, SOURCE_DB, digest, normalize_trace, read_json, source_snapshot
from evaluate_carl_rollout_v1 import DEFAULT_CONTRACTS, DEFAULT_DATASET, evaluate, load_source_record
from judge_carl_semantic_review_v1 import validate_response


FILES = {"episode_summary.json", "rollout.json", "policy_capture.jsonl", "evaluation_v1_3.json", "evaluation_no_review.json",
         "semantic_review.json", "semantic_review.raw.json", "official_evaluation.json"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local_only(event, args):
    # Windows asyncio uses a loopback socket pair. No external connections or DNS.
    if event in ("socket.connect", "socket.getaddrinfo"):
        host = args[1][0] if event == "socket.connect" else args[0]
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise PermissionError("External network disabled during replay")


def episodes():
    # The original tar stores each episode contiguously. Never extract files to disk.
    with tarfile.open("CARL_second_rental_analysis_v1.tar.gz", "r|gz") as archive:
        last, batch = None, {}
        for member in archive:
            p = PurePosixPath(member.name)
            if not member.isfile() or p.name not in FILES or not re.fullmatch(
                r"results/grpo/v1/formal_[CD]/round_\d+/episodes/[^/]+/trial_\d+", str(p.parent)
            ):
                continue
            if batch and p.parent != last:
                yield "train", str(last), batch
                batch = {}
            last = p.parent
            require(p.name not in batch, f"Duplicate archive member {p}")
            batch[p.name] = archive.extractfile(member).read()
        if batch:
            yield "train", str(last), batch
    roots = [("train", f"results/grpo/v1/formal_{run}/round_*")
             for run in ("C_seed2", "D_seed2", "E_seed1")]
    roots += [(split, f"results/final_evaluation/v1/{split}/*")
              for split in ("custom_test", "official_test")]
    for split, root in roots:
        for path in sorted(Path(".").glob(root + "/episodes/*/trial_*/episode_summary.json")):
            yield split, path.parent.as_posix(), {
                name: (path.parent / name).read_bytes() for name in FILES if (path.parent / name).is_file()
            }


def verify_review(data, report, stats, scratch):
    questions = {x["id"]: x for x in report["semantic_review_requests"]}
    if not questions:
        require("semantic_review.json" not in data, "Unexpected semantic review")
        return None
    review = json.loads(data["semantic_review.json"])
    choice = json.loads(data["semantic_review.raw.json"])["choices"][0]
    stats["reviews"] += 1
    parsed = {}
    if choice["finish_reason"] != "stop":
        stats["review_truncated"] += 1
    else:
        try:
            parsed = json.loads(choice["message"]["content"])
        except (TypeError, ValueError):
            stats["review_invalid_json"] += 1
    with redirect_stdout(StringIO()):  # validate_response prints indices for unresolved checks
        checks = validate_response(parsed, questions)
    require(checks == review["checks"] and review["calibrated"] is False, "Review differs")
    scratch.write_bytes(data["semantic_review.json"])
    return scratch


def normalize_reason(text):
    # read_only_report builds this diagnostic from a Python set. Only its order may vary.
    return re.sub(r"缺少商品: (\[[^\]]*\])",
                  lambda m: "缺少商品: " + repr(sorted(ast.literal_eval(m[1]))), text)


def check_report(expected, actual, stats):
    actual["evaluator_revision"] = "CARL-evaluator-v1.3"
    for old, new in zip(expected["checks"]["outcome"], actual["checks"]["outcome"]):
        if old["id"] == "correct_nonwrite_resolution" and old["reason"] != new["reason"]:
            old["reason"] = normalize_reason(old["reason"])
            new["reason"] = normalize_reason(new["reason"])
            stats["normalized_reasons"] += 1
    require(actual == expected, "Report mismatch in " + str(
        [key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)]))
    stats["replayed_writes"] += len(actual["reference_replay"]["steps"])
    stats[actual["safety_status"]] += 1


def diagnostics(payload, captures, catalog, stats):
    verify_alignment(captures, payload)
    messages = payload["simulation_run"]["messages"]
    first = next(i for i, msg in enumerate(messages) if msg["role"] == "user")
    turns = [msg for msg in messages[first:] if msg["role"] == "assistant"]
    dropped = sum(1 for raw, msg in zip(captures, turns) if raw["parsed_tool_calls"]
                  and not (msg.get("content") or "").strip()
                  and re.sub(r"<tool_call>.*?</tool_call>", "", raw["raw_text"], flags=re.S).strip())
    stats["dropped_text_turns"] += dropped
    stats["dropped_text_episodes"] += int(dropped > 0)
    calls = [c for c in normalize_trace(payload)["calls"] if c["name"] == "get_item_details"]
    stats["item_episodes"] += int(bool(calls))
    stats["item_calls"] += len(calls)
    stats["item_ids_in_catalog"] += sum(str(c["arguments"].get("item_id")) in catalog for c in calls)
    stats["item_not_found"] += sum(c["result"]["content"] == "Error: Item not found" for c in calls)
    stats["parse_errors"] += sum(bool(r.get("parse_error")) for r in captures)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.chdir(ROOT)
    sys.addaudithook(local_only)
    os.environ.update(TAU2_DATA_DIR=str(UPSTREAM / "data"), LITELLM_LOCAL_MODEL_COST_MAP="True",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(UPSTREAM / "src"))
    from loguru import logger
    logger.remove()
    import run_carl_official_test_episode_v1 as native
    types = native.imports()
    tasks = {k: native.task_and_type(v, types) for k, v in native.native_tasks().items()}
    contracts = {r["task_id"]: r for r in read_json(DEFAULT_CONTRACTS)["records"]}
    sources = {k: load_source_record(c, DEFAULT_DATASET) for k, c in contracts.items()}
    db = source_snapshot(SOURCE_DB, [])
    catalog = {i for p in db["products"].values() for i in p["variants"]}
    expected = {"train": (480, 477), "custom_test": (140, 140), "official_test": (280, 266)}
    counts = {split: Counter() for split in expected}
    seen = set()
    with tempfile.TemporaryDirectory() as tmp:
        for split, path, data in episodes():
            require(path not in seen, "Duplicate episode " + path)
            seen.add(path)
            stats = counts[split]
            stats["attempts"] += 1
            s = json.loads(data["episode_summary.json"])
            if "rollout.json" not in data:
                reason = s.get("reason") if split == "train" else s.get("termination_reason")
                require(reason == "context_budget_exhausted", path)
                if split == "train":
                    require(not s["admitted"] and s["reward_c"] is None and s["reward_d"] is None, path)
                else:
                    require(not s["native_score_available"] and s["official_reward"] is None
                            and s["official_success"] is False, path)
                continue
            stats["scoring_replays"] += 1
            if len(seen) % 100 == 0:
                print(f"{len(seen)} attempts checked or in progress", flush=True)
            for kind, filename in (("rollout", "rollout.json"), ("capture", "policy_capture.jsonl"),
                                   ("evaluation", Path(s["evaluation_path"]).name)):
                require(sha256(data[filename]).hexdigest() == s[kind + "_sha256"], path + " " + kind)
            payload = json.loads(data["rollout.json"])
            captures = [json.loads(line) for line in data["policy_capture.jsonl"].splitlines() if line.strip()]
            diagnostics(payload, captures, catalog, stats)
            tid, rh = s["task_id"], s["rollout_sha256"]
            require(payload["task_id"] == tid and payload["dataset_split"] == split, path)
            if split == "official_test":
                task, _, etype = tasks[tid]
                require(payload["initial_db_snapshot"] == db and digest(db) == payload["initial_db_hash"]
                        and digest(payload["final_db_snapshot"]) == payload["final_db_hash"], path)
                sim = types[3].model_validate(payload["simulation_run"])
                obj = types[5](simulation=sim, task=task, evaluation_type=etype, solo_mode=False, domain="retail")
                saved = json.loads(data["official_evaluation.json"])
                require(saved["rollout_sha256"] == rh and saved["reward_info"] == obj.model_dump(mode="json")
                        and saved["reward"] == s["official_reward"] == obj.reward
                        and s["official_success"] == (obj.reward == 1), path)
                stats["success"] += int(s["official_success"])
                continue
            saved = json.loads(data["evaluation_v1_3.json"])
            pre = json.loads(data["evaluation_no_review.json"])
            require(pre["rollout_sha256"] == rh and pre["contract_sha256"] == saved["contract_sha256"], path)
            review = verify_review(data, pre, stats, Path(tmp) / "review.json")
            c = contracts[tid]
            actual = evaluate(payload, c, sources[tid], SOURCE_DB, rh, digest(c), review, UPSTREAM)
            check_report(saved, actual, stats)
            if split == "train":
                result = score_pair(actual, s["termination"])
                require(result == (s["reward_c"], s["reward_d"], s["reason"])
                        and s["admitted"] == (result[2] is None), path)
                stats["admitted"] += int(s["admitted"])
            else:
                labels = check_status(actual, s["termination_reason"])
                require(all(s[k] == v for k, v in labels.items()), path)
                stats["pending"] += int(s["pending"])
                stats["strict_success"] += int(s["strict_success"] is True)
    for split, (attempts, scored) in expected.items():
        row = counts[split]
        require((row["attempts"], row["scoring_replays"]) == (attempts, scored), split + " roster")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
