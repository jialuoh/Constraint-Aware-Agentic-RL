"""Regression checks that also run without training artifacts or the retail DB."""
import csv
import json
import hashlib
from collections import Counter
from pathlib import Path

from verify_carl_results_v1 import check_tables, check_replay
from verify_carl_grpo_v1 import public_tables

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "docs/experiments"
PUBLIC = ROOT / "results/public_summary/v1"


def plan(name):
    return json.loads((PLANS / f"carl_{name}_plan_v1.json").read_bytes())


def test_frozen_sources():
    for stage in ("grpo", "grpo_third_rental", "final_evaluation", "final_suite"):
        p = plan(stage)
        for key in ("source_sha256", "new_source_sha256"):
            for name, expected in p.get(key, {}).items():
                if name.startswith(("scripts/", "tests/", "docs/experiments/")):
                    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    for stage in ("grpo_third_rental", "final_evaluation"):
        assert plan(stage)["parent_plan_sha256"] == hashlib.sha256(
            (PLANS / "carl_grpo_plan_v1.json").read_bytes()).hexdigest()
    assert plan("final_suite")["custom_plan_sha256"] == hashlib.sha256(
        (PLANS / "carl_final_evaluation_plan_v1.json").read_bytes()).hexdigest()


def test_roster():
    with (PUBLIC / "task_roster.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["task_id"] for r in rows}) == 140
    assert Counter(r["split"] for r in rows) == {"train": 100, "validation": 20, "custom_test": 20}
    groups = {(r["source_group"], r["split"]) for r in rows}
    assert len(groups) == len({g for g, _ in groups}) == 116
    assert Counter(s for _, s in groups) == {"train": 78, "validation": 18, "custom_test": 20}
    custom = {r["task_id"] for r in rows if r["split"] == "custom_test"}
    assert custom == set(plan("final_evaluation")["custom_tasks"])
    official = set(plan("final_suite")["official_task_ids"])
    assert len(official) == 40
    assert all(official.isdisjoint(g.split("_")[1:]) for g, _ in groups if g.startswith("tasks_"))
    assert all(r["sft"] in {"0", "1"} and r["grpo"] in {"0", "1"} and
               (r["split"] == "train" or r["sft"] == r["grpo"] == "0") for r in rows)
    demos = {r["task_id"] for r in rows if r["sft"] == "1"}
    trained = {r["task_id"]: r for r in rows if r["grpo"] == "1"}
    assert (len(demos), len(trained), len(demos.intersection(trained))) == (83, 24, 20)
    assert len({r["source_group"] for r in trained.values()}) == 24
    roster = plan("grpo")["formal_roster"]
    assert set(trained) == {r["task_id"] for r in roster}
    for r in roster:
        task = trained[r["task_id"]]
        assert r["category"] == task["primary_category"] and r["source_group"] == task["source_group"]
        assert r["sft_seen"] == (r["task_id"] in demos)


def test_frozen_tables():
    check_tables()
    check_replay()
    public_tables()
