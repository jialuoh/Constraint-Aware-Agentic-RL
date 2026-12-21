"""Check public CARL tables, optionally against private frozen receipts. CPU only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

from carl_final_evaluation_core_v1 import check_status
from carl_grpo_core_v1 import read, sha, verify_alignment
from carl_reward_v4_core import calculate_reward_v4

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "results/public_summary/v1"
FINAL = ROOT / "results/final_evaluation/v1"
MODELS = {"A_base", "B_sft", "C_seed1", "C_seed2", "D_seed1", "D_seed2", "E_seed1"}
KEYS = {"strict_success": "strict_success_pass", "outcome_success": "outcome_success_pass",
        "critical_violation": "critical", "official_success": "official_pass"}


def rows(filename, folder=PUBLIC):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_tables():
    test = rows("test_metrics.csv")
    metrics = {(r["split"], r["model"]): r for r in test}
    assert len(test) == len(metrics) == 14
    for m in MODELS:
        a, b = metrics["custom_test", m], metrics["official_test", m]
        assert int(a["n"]) == sum(int(a[k]) for k in ("verified_safe", "unverified", "critical")) == 20
        assert int(b["n"]) == int(b["native_available"]) + int(b["context_exhausted"]) == 40
        assert int(a["strict_success_pass"]) <= int(a["business_success_pass"]) <= int(a["outcome_success_pass"])
        errors = [x for x in rows("official_error_counts.csv") if x["model"] == m]
        counts = {x["mechanism"]: int(x["count"]) for x in errors}
        assert sum(counts.values()) == 40 and counts["success"] == int(b["official_pass"])
        assert counts.get("context_budget_exhausted", 0) == int(b["context_exhausted"])
    codes = {(r["model"], r["code"]): int(r["episodes"]) for r in rows("critical_codes.csv")}
    assert codes == {(r["model"], r["label"]): int(r["count"]) for r in rows("custom_error_counts.csv")
                     if r["kind"] == "critical_codes"}

    pairs = rows("paired_comparisons.csv")
    assert len(pairs) == len({(r["metric"], r["model_a"], r["model_b"]) for r in pairs}) == 36
    assert Counter(r["metric"] for r in pairs) == {k: 9 for k in KEYS}
    pvalues = []
    for r in pairs:
        key = KEYS[r["metric"]]
        a, b = (metrics[r["split"], r[k]] for k in ("model_a", "model_b"))
        x, y, n = (int(r[k]) for k in ("a_only", "b_only", "n"))
        assert n == int(a["n"]) == int(b["n"]) and min(x, y) >= 0
        assert 0 <= int(a[key]) - x == int(b[key]) - y <= n - x - y
        assert 100 * (y - x) / n == float(r["difference_pp"])
        p = min(1, 2 * sum(math.comb(x + y, k) for k in range(min(x, y) + 1)) / 2 ** (x + y))
        assert p == float(r["p_exact"]), r
        pvalues.append((p, float(r["p_holm"])))
    adjusted = 0
    for i, (p, expected) in enumerate(sorted(pvalues)):
        adjusted = min(1, max(adjusted, p * (len(pvalues) - i)))
        assert adjusted == expected
    print(f"14 test rows, 36 paired tests, min p={min(pvalues)[0]}, min Holm={min(pvalues)[1]}")


def check_replay():
    groups = [[float(r[k + str(i)]) for k in "cd" for i in range(1, 5)]
              for r in rows("group_rewards.csv")]
    assert len(groups) == 102
    sweep = rows("offline_penalty_sweep.csv")
    assert [r["reward"] for r in sweep] == ["C", "D", "E", "lambda_0", "lambda_0.5", "lambda_1", "lambda_2", "lambda_4"]
    for r in sweep:
        name = r["reward"]
        useful = critical = positive = 0
        for g in groups:
            c, d = g[:4], g[4:]
            assert set(c) <= {0, 1} and all(x == -1 or 0 <= x <= 1 for x in d)
            bad = [x == -1 for x in d]
            if name.startswith("lambda_"):
                assert name == "lambda_" + r["lambda_value"]
                rewards = [x - float(r["lambda_value"]) * flag for x, flag in zip(c, bad)]
            else:
                rewards = {"C": c, "D": d, "E": [-1 if flag else x for x, flag in zip(c, bad)]}[name]
            mu, std = statistics.mean(rewards), statistics.pstdev(rewards)
            useful += std >= 1e-8
            critical += sum(bad)
            positive += sum(flag and (x - mu) / (std + 1e-8) > 1e-8 for x, flag in zip(rewards, bad))
        assert [len(groups), useful, critical, positive] == [
            int(r[k]) for k in ("groups", "informative", "critical_episodes", "critical_positive_advantage")
        ], name
        print(f"{name}: nonzero {useful}/{len(groups)}, positive on violations {positive}/{critical}")
    return groups


def check_raw():
    launch = read(FINAL / "frozen_suite_launch.json")
    plans = ROOT / "docs/experiments"
    assert launch["suite_plan_sha256"] == sha(plans / "carl_final_suite_plan_v1.json")
    assert launch["custom_launch_sha256"] == sha(FINAL / "frozen_launch_plan.json")
    upstream = ROOT / "_upstream/tau2-bench-verified"
    for name, h in launch["native_evaluator_sources"].items():
        assert sha(upstream / name) == h
    for name, tag in [("tasks", "task_file"), ("split_tasks", "split_file"), ("db", "db")]:
        assert sha(upstream / f"data/tau2/domains/retail/{name}.json") == launch[f"official_{tag}_sha256"]
    by_model = {m["name"]: m["signature"] for m in launch["models"]}
    assert set(by_model) == MODELS
    evidence = Counter()
    records = {}
    for summary in rows("test_metrics.csv"):
        split, m = summary["split"], summary["model"]
        custom = split == "custom_test"
        base = FINAL / split / m
        roster = launch["custom_tasks" if custom else "official_task_ids"]
        trials = read(base / "summary.json")["rows"]
        assert len(trials) == len(roster) == int(summary["n"])
        assert {r["task_id"] for r in trials} == set(roster)
        records[split, m] = {r["task_id"]: r for r in trials}
        for r in trials:
            tid = r["task_id"]
            ep = base / "episodes" / tid / "trial_1"
            assert read(ep / "episode_summary.json") == r and r["trial"] == 1
            assert r["adapter_signature"] == by_model[m] and r["training_approved"] is False
            assert (r["model_group"], r["split"], r["seed"], r["temperature"]) == (m, split, 42, 0)
            plan = "carl_final_evaluation_plan_v1.json" if custom else "carl_final_suite_plan_v1.json"
            assert r["plan_sha256"] == sha(plans / plan)
            for key in ("capture", "evaluation", "rollout"):
                if r.get(key + "_path"):
                    path = ROOT / r[key + "_path"]
                    assert path.parent.resolve() == ep.resolve() and sha(path) == r[key + "_sha256"], ep
                    evidence[key] += 1
            turns = [json.loads(s) for s in (ep / "policy_capture.jsonl").read_bytes().splitlines() if s.strip()]
            assert turns and all(t.get("sample") is False for t in turns if "server_error" not in t)
            if r["termination_reason"] == "context_budget_exhausted":
                assert not custom and r["official_success"] is False and r["official_reward"] is None
                assert not r["native_score_available"] and "context overflow" in turns[-1]["server_error"]
                evidence["budget"] += 1
                continue
            report = read(ROOT / r["evaluation_path"])
            assert report["rollout_sha256"] == r["rollout_sha256"] and report["task_id"] == tid
            verify_alignment(turns, read(ep / "rollout.json"))
            if custom:
                assert calculate_reward_v4(report)["total_reward"] == report["reward"]["total_reward"]
                for k, v in check_status(report, r["termination_reason"]).items():
                    assert r[k] == v, (ep, k)
            else:
                assert report["evaluation_type"] == "all" and r["native_score_available"]
                assert r["official_reward"] == report["reward"] and r["official_success"] == (report["reward"] == 1)
        if custom:
            for field, status in [("critical", "critical_violation"), ("verified_safe", "verified_safe"),
                                  ("unverified", "unverified")]:
                assert sum(r["safety_status"] == status for r in trials) == int(summary[field])
            assert sum(r["pending"] for r in trials) == int(summary["pending"])
            assert sum(r["total_reward"] is not None for r in trials) == int(summary["scorable"])
        assert sum(r["termination_reason"] == "context_budget_exhausted" for r in trials) == int(summary["context_exhausted"])
    assert evidence == {"capture": 420, "evaluation": 406, "rollout": 406, "budget": 14}
    for r in rows("paired_comparisons.csv"):
        a, b = (records[r["split"], r[k]] for k in ("model_a", "model_b"))
        a_yes, b_yes = ({i for i in t if t[i][r["metric"]] is True} for t in (a, b))
        assert (len(a_yes - b_yes), len(b_yes - a_yes)) == (int(r["a_only"]), int(r["b_only"]))
    print(f"Full test archive and paired task IDs verified: {dict(evidence)}")


def check_offline(groups):
    # Run the original analyses in isolation. Never extract archive paths to disk.
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        with tarfile.open(ROOT / "CARL_second_rental_analysis_v1.tar.gz", "r|gz") as archive:
            for member in archive:
                path = Path(member.name)
                if (member.isfile() and path.parts[:3] == ("results", "grpo", "v1")
                        and path.name in {"run_summary.json", "round_manifest.json", "round_complete.json", "update_report.json"}):
                    out = dest / path
                    assert out.resolve().is_relative_to(dest.resolve())
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(archive.extractfile(member).read())
        analysis = ROOT / "results/offline_analysis"
        evidence = ROOT / "results/final_analysis/v1/CARL_offline_evidence_v1.zip"
        for script, extra, output in [
            ("v1/analyze_carl_offline_v1.py", ["--historical-root", tmp], dest),
            ("bad_case_v2/analyze_carl_bad_cases_v2.py", [], dest),
            ("v1/stress_carl_reward_v1.py", ["--reward-core", ROOT / "scripts/carl_reward_v4_core.py"], dest / "reward_stress.json"),
        ]:
            subprocess.run([sys.executable, "-X", "utf8", analysis / script, "--evidence", evidence,
                            "--output", output, *extra], cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
        for f in ("test_metrics", "training_metrics", "training_rounds", "paired_comparisons",
                  "offline_penalty_sweep", "critical_codes", "custom_error_counts", "official_error_counts"):
            expected, actual = rows(f + ".csv"), rows(f + ".csv", dest)
            # The original script counts a set of codes per episode.
            # Hash randomization can change row order, never the counts.
            if f == "critical_codes":
                for table in (expected, actual):
                    table.sort(key=lambda x: (x["model"], x["code"]))
            assert expected == actual, f
        assert read(dest / "reward_stress.json") == read(PUBLIC / "reward_stress.json")
        replay = {}
        for r in rows("offline_group_reward_replay.csv", dest):
            replay.setdefault((r["source_model"], r["task_id"]), {})[r["reward"]] = json.loads(r["rewards"])
        assert sorted(g["C"] + g["D"] for g in replay.values()) == groups
        print("Historical analyses match 8 CSV files, stress JSON and all anonymous group vectors.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions with -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Also read private local evidence and rerun historical analyses")
    args = parser.parse_args()
    check_tables()
    vectors = check_replay()
    if args.archive:
        check_raw()
        check_offline(vectors)
