import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path("results/first_rental/v1")
OUT = ROOT / "comparison"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["base_validation", "sft_validation"]

FIELDS = [
    "episode_integrity",
    "outcome_success",
    "business_success",
    "strict_success",
    "critical_violation",
    "safety_status",
    "pending",
    "total_reward",
    "tool_call_count",
    "technical_successful_calls",
    "protocol_diagnostics",
    "raw_parse_errors",
    "generation_turns",
    "generated_tokens",
    "prompt_tokens",
    "generation_seconds",
    "termination_reason",
    "training_approved",
]

all_data = {}

for group in GROUPS:
    records = []

    for f in sorted((ROOT / group).glob("*/trial_*/episode_summary.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["_path"] = str(f)
        records.append(d)

    all_data[group] = {
        d["task_id"]: d for d in records
    }

    print("\n" + "=" * 65)
    print(group, "记录数:", len(records))

    for field in FIELDS:
        values = [d.get(field) for d in records]
        counts = Counter(str(v) for v in values)

        print(f"\n{field}:")
        print(dict(counts))

    # 只对非空、有效的数值计算均值
    for field in [
        "total_reward",
        "tool_call_count",
        "generation_turns",
        "generated_tokens",
        "prompt_tokens",
        "generation_seconds",
    ]:
        vals = [
            d[field] for d in records
            if isinstance(d.get(field), (int, float))
            and not isinstance(d.get(field), bool)
        ]

        if vals:
            print(
                f"{field} mean={sum(vals)/len(vals):.3f}, "
                f"valid_n={len(vals)}"
            )

    # 导出完整记录
    with open(OUT / f"{group}_records.csv", "w",
              newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task_id"] + FIELDS + ["_path"],
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)


# 配对任务比较
print("\n" + "=" * 65)
print("BASE / SFT PAIRED COMPARISON")

base = all_data["base_validation"]
sft = all_data["sft_validation"]

paired = []

for task_id in sorted(set(base) & set(sft)):
    b = base[task_id]
    s = sft[task_id]

    row = {"task_id": task_id}

    for field in [
        "episode_integrity",
        "business_success",
        "strict_success",
        "critical_violation",
        "safety_status",
        "total_reward",
        "termination_reason",
        "training_approved",
    ]:
        row["base_" + field] = b.get(field)
        row["sft_" + field] = s.get(field)

    paired.append(row)

    print(
        task_id,
        "| Base:", b.get("safety_status"),
        b.get("total_reward"),
        "| SFT:", s.get("safety_status"),
        s.get("total_reward")
    )

with open(OUT / "paired_comparison.csv", "w",
          newline="", encoding="utf-8-sig") as f:
    if paired:
        writer = csv.DictWriter(f, fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)

summary = {
    "base_count": len(base),
    "sft_count": len(sft),
    "paired_count": len(paired),
    "base_only": sorted(set(base) - set(sft)),
    "sft_only": sorted(set(sft) - set(base)),
    "note": "Null and unverified outcomes are not counted as failures or successes."
}

(OUT / "comparison_manifest.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n报告已保存:", OUT)
print("配对任务:", len(paired))
print("BASE ONLY:", summary["base_only"])
print("SFT ONLY:", summary["sft_only"])
