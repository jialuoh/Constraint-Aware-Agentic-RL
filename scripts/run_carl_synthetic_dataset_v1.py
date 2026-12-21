#!/usr/bin/env python3
"""CARL V1 runner adapter for independent synthetic task records.

This is a new entry point. It does not overwrite the legacy seed-based runner.
First use --validate-only to validate Tau2 Task/UserInstructions model parsing.
A rollout requires an explicit --task-id to prevent accidental batch execution.
"""
import argparse
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_SRC = ROOT / "_upstream" / "tau2-bench-verified" / "src"
sys.path.insert(0, str(UPSTREAM_SRC))

from tau2.data_model.tasks import Task, StructuredUserInstructions
from tau2.agent.llm_agent import LLMAgent
from tau2.user.user_simulator import UserSimulator
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.domains.retail.environment import get_environment

DATASET_PATH = ROOT / "docs" / "dataset" / "dataset_v1_synthetic_task_records_v1.json"
RAW_DB_PATH = ROOT / "_upstream" / "tau2-bench-verified" / "data" / "tau2" / "domains" / "retail" / "db.json"
OUTPUT_ROOT = ROOT / "results" / "rollouts" / "synthetic_task_records_v1"

MODEL_DEFAULT = os.getenv("CARL_MODEL", "openai/deepseek-flash")
API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
API_KEY = os.getenv("DEEPSEEK_API_KEY")

AGENT_LLM_ARGS = {
    "api_base": API_BASE,
    "api_key": API_KEY,
    "temperature": 0.0,
    "max_tokens": 4096,
    "timeout": 180,
    "extra_body": {"thinking": {"type": "disabled"}},
}
USER_LLM_ARGS = {
    "api_base": API_BASE,
    "api_key": API_KEY,
    "temperature": 0.0,
    "max_tokens": 1024,
    "timeout": 180,
    "extra_body": {"thinking": {"type": "disabled"}},
}
WRITE_TOOLS = {
    "cancel_pending_order", "return_delivered_order_items",
    "exchange_delivered_order_items", "modify_pending_order_items",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def to_jsonable(value: Any):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return value.dict()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return str(value)


def find_retail_db(obj, seen=None, depth=0):
    """Find the RetailDB held by the Tau2 environment without assuming one attribute name."""
    if seen is None:
        seen = set()
    if obj is None or depth > 5 or id(obj) in seen:
        return None
    seen.add(id(obj))
    if obj.__class__.__name__ == "RetailDB" and hasattr(obj, "model_dump"):
        return obj
    if isinstance(obj, dict):
        values = obj.values()
    elif isinstance(obj, (list, tuple, set)):
        values = obj
    elif hasattr(obj, "__dict__"):
        values = vars(obj).values()
    else:
        return None
    for value in values:
        found = find_retail_db(value, seen, depth + 1)
        if found is not None:
            return found
    return None


def snapshot_database(environment):
    db = find_retail_db(environment)
    if db is None:
        raise RuntimeError(
            "Could not locate RetailDB inside the Tau2 environment. "
            "No snapshot was written; inspect environment attributes before proceeding."
        )
    snapshot = db.model_dump(mode="json")
    encoded = json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return snapshot, hashlib.sha256(encoded).hexdigest()


def build_episode(record: dict):
    """Use the standalone Tau2 Task definition; do not look up a seed task."""
    native_definition = record.get("native_task_definition")
    if not native_definition:
        raise ValueError(f"{record.get('sample_id')}: missing native_task_definition")

    task = Task.model_validate(native_definition)
    if task.id != record["sample_id"]:
        raise ValueError(f"Task ID mismatch: {task.id} != {record['sample_id']}")
    if task.evaluation_criteria is None:
        raise ValueError(f"{task.id}: evaluation_criteria is None; refusing unconditional-reward execution")

    metadata = record["simulator_metadata"]
    simulator_instructions = StructuredUserInstructions.model_validate({
        "domain": "retail",
        "reason_for_call": metadata["reason_for_call"],
        "known_info": metadata.get("known_info"),
        "unknown_info": metadata.get("unknown_info"),
        "task_instructions": metadata["task_instructions"],
    })
    return task, simulator_instructions


def verify_database_hash(selected):
    if not RAW_DB_PATH.exists():
        raise FileNotFoundError(f"Retail DB file not found: {RAW_DB_PATH}")
    actual_hash = hashlib.sha256(RAW_DB_PATH.read_bytes()).hexdigest()
    expected_hashes = {r.get("design_metadata", {}).get("database_source_hash") for r in selected}
    expected_hashes.discard(None)
    if len(expected_hashes) != 1:
        raise ValueError(f"Expected one frozen source DB hash across selected tasks, found: {expected_hashes}")
    expected_hash = next(iter(expected_hashes))
    if actual_hash != expected_hash:
        raise RuntimeError(
            "The local Retail DB does not match the database used to construct these tasks. "
            f"Expected {expected_hash}, got {actual_hash}. Refusing to run."
        )
    return actual_hash


def select_records(dataset: dict, args):
    records = dataset.get("records", [])
    by_id = {r["sample_id"]: r for r in records}
    if args.task_id:
        if args.task_id not in by_id:
            raise KeyError(f"Unknown task ID: {args.task_id}")
        selected = [by_id[args.task_id]]
        if args.split and selected[0]["dataset_split"] != args.split:
            raise ValueError(f"{args.task_id} belongs to {selected[0]['dataset_split']}, not {args.split}")
    elif args.split:
        selected = [r for r in records if r["dataset_split"] == args.split]
        if args.limit is not None:
            selected = selected[:args.limit]
    else:
        raise ValueError("Provide --task-id or --split.")

    if not selected:
        raise ValueError("No records matched the requested task/split.")
    if any(r["dataset_split"] == "custom_test" for r in selected) and not args.allow_custom_test:
        raise PermissionError("Custom Test is frozen for final evaluation. Add --allow-custom-test explicitly to run it.")
    return selected


def validate_records(selected):
    validated = []
    for record in selected:
        task, simulator_instructions = build_episode(record)
        write_actions = [
            a for a in task.evaluation_criteria.actions
            if getattr(a, "name", None) in WRITE_TOOLS
        ]
        validated.append((record, task, simulator_instructions, len(write_actions)))
    return validated


def run_one(record, task, simulator_instructions, args):
    if not API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set in this PowerShell session.")
    if record.get("environment", {}).get("state_patch"):
        raise RuntimeError("This V1 runner only accepts empty state_patch records.")

    print("=" * 76)
    print("CARL V1 — SYNTHETIC TASK ROLLOUT WITH DATABASE SNAPSHOTS")
    print("=" * 76)
    print("Task:", task.id)
    print("Split:", record["dataset_split"])
    print("Source group:", record["provenance"]["source_group_id"])
    print("Model:", args.model)
    print("Reference actions:", len(task.evaluation_criteria.actions))

    print("\n[1/5] Initialize fresh Retail environment")
    environment = get_environment()
    tools = environment.get_tools()
    before_snapshot, before_hash = snapshot_database(environment)
    print("Domain:", environment.get_domain_name())
    print("Tools:", len(tools))
    print("Initial DB snapshot hash:", before_hash)

    print("\n[2/5] Initialize Agent and User Simulator")
    agent_args = dict(AGENT_LLM_ARGS)
    user_args = dict(USER_LLM_ARGS)
    agent_args["api_key"] = API_KEY
    user_args["api_key"] = API_KEY
    agent = LLMAgent(
        tools=tools,
        domain_policy=environment.get_policy(),
        llm=args.model,
        llm_args=agent_args,
    )
    user = UserSimulator(
        tools=None,
        instructions=simulator_instructions,
        llm=args.model,
        llm_args=user_args,
    )

    print("\n[3/5] Initialize Orchestrator")
    orchestrator = Orchestrator(
        domain="retail",
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=args.max_steps,
        max_errors=args.max_errors,
        seed=args.seed,
        validate_communication=True,
    )

    print("\n[4/5] Run simulation")
    run_result = orchestrator.run()

    print("\n[5/5] Capture final database snapshot")
    after_snapshot, after_hash = snapshot_database(environment)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_dir = args.output_root / task.id
    task_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_db_file_sha256": hashlib.sha256(RAW_DB_PATH.read_bytes()).hexdigest(),
        "task_id": task.id,
        "dataset_split": record["dataset_split"],
        "source_group_id": record["provenance"]["source_group_id"],
        "source_pool": record["provenance"]["source_pool"],
        "model": args.model,
        "timestamp": timestamp,
        "initial_db_hash": before_hash,
        "final_db_hash": after_hash,
        "database_changed": before_hash != after_hash,
        "reference_actions": record["evaluation"]["reference_actions"],
        "state_assertions": record["evaluation"]["state_assertions"],
        "initial_db_snapshot": before_snapshot,
        "final_db_snapshot": after_snapshot,
        "simulation_run": to_jsonable(run_result),
    }
    output = task_dir / f"run_with_snapshots_{timestamp}.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== ROLLOUT FINISHED ==========")
    print("Task:", task.id)
    print("Split:", record["dataset_split"])
    print("Initial DB hash:", before_hash)
    print("Final DB hash:", after_hash)
    print("Database changed:", before_hash != after_hash)
    print("Saved:", output)
    print("This run captures official Tau2 evaluation and state evidence; CARL overlay/Reward V4 are not yet integrated.")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--split", choices=["train", "validation", "custom_test"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only used with --split --validate-only.")
    parser.add_argument("--allow-custom-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--max-errors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and not args.split:
        raise ValueError("--limit requires --split.")
    if not args.validate_only and not args.task_id:
        raise ValueError("For safety, an actual rollout requires one explicit --task-id; batch rollout is disabled in this runner.")

    dataset = read_json(args.dataset)
    selected = select_records(dataset, args)
    source_db_hash = verify_database_hash(selected)
    validated = validate_records(selected)

    print("Frozen Retail DB SHA-256:", source_db_hash)
    print("Validated Tau2 Task/UserInstructions payloads:", len(validated))
    for record, task, simulator_instructions, write_count in validated:
        print(
            f"- {task.id} | split={record['dataset_split']} | "
            f"source_group={record['provenance']['source_group_id']} | "
            f"actions={len(task.evaluation_criteria.actions)} | write_actions={write_count}"
        )

    if args.validate_only:
        print("VALIDATE-ONLY PASSED: no environment, model API, or rollout was started.")
        return

    record, task, simulator_instructions, _ = validated[0]
    run_one(record, task, simulator_instructions, args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except Exception as exc:
        print(f"\nRUN FAILED: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
