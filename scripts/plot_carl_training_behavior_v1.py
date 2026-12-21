"""Training diagnostics from archived CARL data; no GPU, model or API."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"C_seed1":"formal_C","D_seed1":"formal_D","C_seed2":"formal_C_seed2",
          "D_seed2":"formal_D_seed2","E_seed1":"formal_E_seed1"}
NAMES = {"C_seed1":"C seed 1","D_seed1":"D seed 1","C_seed2":"C seed 2",
         "D_seed2":"D seed 2","E_seed1":"E seed 1"}
COLORS = {"A":"#92989c","B":"#50555b","C":"#3f6e97","D":"#c06b3e","E":"#387d76"}

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def validation_rows(rescore_path):
    data = json.loads(rescore_path.read_text(encoding="utf-8-sig"))
    assert data["version"] == "CARL-evaluator-v1.3"
    assert data["training_performed"] is False
    rosters, out = [], []
    for group, model in [("base_validation","A_base"),("sft_validation","B_sft")]:
        rows = [r for r in data["rows"] if r["group"] == group]
        assert len(rows) == 20
        rosters.append({(r["task_id"],r["trial"]) for r in rows})
        assert len(rosters[-1]) == 20
        ep = [r["new"] for r in rows]
        assert all(e["training_approved"] is False for e in ep)
        summary = data["groups"][group]
        result = dict(model=model,attempts=len(ep),
                      integrity_pass=sum(e["episode_integrity"]=="pass" for e in ep))
        for name in ("outcome","strict","business"):
            result[name+"_pass"] = sum(e[name+"_success"] is True for e in ep)
            result[name+"_unknown"] = sum(e[name+"_success"] is None for e in ep)
            assert result[name+"_pass"] == summary[name]["pass"]
            assert result[name+"_unknown"] == summary[name]["unknown"]
        result["critical_confirmed"] = sum(e["critical_violation"] is True for e in ep)
        assert result["critical_confirmed"] == summary["critical"]
        scores = [e["total_reward"] for e in ep if e["total_reward"] is not None]
        result["scorable"] = len(scores)
        result["sum_v4"] = mean(scores)*len(scores)
        result["mean_v4_scorable"] = mean(scores)
        assert abs(mean(scores)-summary["mean_reward_scorable_only"])<1e-10
        out.append(result)
    assert rosters[0] == rosters[1]
    return out

def round_rows(root, evidence=None, historical_root=None):
    z = ZipFile(evidence) if evidence else None
    members = set(z.namelist()) if z else set()
    def raw(rel):
        if rel in members:
            return z.read(rel)
        for base in (root,historical_root):
            if base and (base/rel).is_file():
                return (base/rel).read_bytes()
        raise FileNotFoundError(rel)
    output = []
    try:
        common_tasks = None
        for model, run in MODELS.items():
            base = f"results/grpo/v1/{run}"
            summary = json.loads(raw(base+"/run_summary.json"))
            assert summary["completed"] and len(summary["rounds"]) == 12
            task_sequence = []
            for q in summary["rounds"]:
                rd = f"{base}/round_{q['round']:03d}"
                payload = raw(rd+"/round_manifest.json")
                assert hashlib.sha256(payload).hexdigest() == q["manifest_sha256"]
                m = json.loads(payload)
                assert json.loads(raw(rd+"/round_complete.json")) == q
                assert m["actor_signature"] == q["actor_before"]
                groups = m["groups"]
                assert len(groups)==2 and all(len(g["episodes"])==4 for g in groups)
                task_sequence.extend(g["task_id"] for g in groups)
                episodes = [e for g in groups for e in g["episodes"]]
                admitted = [e for e in episodes if e["admitted"] is True]
                assert len(episodes)==8
                assert all(e["reward_c"] in (0.,1.) and isinstance(e["reward_d"], (int,float)) for e in admitted)
                scores = [e["reward_d"] for e in admitted]
                output.append(dict(model=model,round=q["round"],attempts=len(episodes),
                    admitted=len(admitted),outcome_pass_admitted=int(sum(e["reward_c"] for e in admitted)),
                    sum_v4_admitted=sum(scores),mean_v4_admitted=mean(scores) if scores else "",
                    critical_confirmed=sum(e.get("safety_status")=="critical_violation" for e in episodes),
                    accepted_groups=q["accepted_groups"],informative_groups=q["informative_groups"],
                    actor_updated=q["actor_updated"]))
            assert len(task_sequence)==24 and len(set(task_sequence))==24
            if common_tasks is None:
                common_tasks = task_sequence
            else:
                assert task_sequence == common_tasks
    finally:
        if z: z.close()
    return output

def validate_aggregate(rounds, training):
    for r in training:
        rows = [x for x in rounds if x["model"]==r["model"]]
        assert len(rows)==12
        n=sum(int(x["admitted"]) for x in rows)
        assert n==int(r["admitted"])
        assert sum(int(x["attempts"]) for x in rows)==int(r["attempts"])
        assert sum(int(x["critical_confirmed"]) for x in rows)==int(r["critical_all"])
        assert sum(int(x["accepted_groups"]) for x in rows)==int(r["accepted_groups"])
        assert sum(int(x["informative_groups"]) for x in rows)==int(r["informative_groups"])
        assert abs(sum(float(x["sum_v4_admitted"]) for x in rows)/n-float(r["v4_admitted"]))<1e-6
        assert abs(sum(int(x["outcome_pass_admitted"]) for x in rows)/n-float(r["outcome_admitted"]))<1e-6

def render(validation, rounds, training, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MultipleLocator
    import numpy as np

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
       "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#7b8185",
       "axes.linewidth":.7,"xtick.color":"#4c5359","ytick.color":"#4c5359",
       "grid.color":"#d9dcde","grid.linewidth":.6,"legend.frameon":False,
       "figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42})
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(figures/f"{name}.{ext}", dpi=200, bbox_inches="tight",pad_inches=.16)
        plt.close(fig)
    def panel(ax,title):
        ax.set_title(title,loc="left",pad=9)
        ax.set_axisbelow(True)
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.9),gridspec_kw={"width_ratios":[2,1]})
    fig.subplots_adjust(left=.085,right=.965,top=.86,bottom=.29,wspace=.35)
    ax=axes[0]; panel(ax,"(a) Confirmed validation outcomes")
    metrics=["outcome_pass","strict_pass","critical_confirmed"]
    x=np.arange(3)
    for i,row in enumerate(validation):
        n=int(row["attempts"])
        vals=[int(row[k])/n for k in metrics]
        bars=ax.bar(x+(i-.5)*.34,vals,.3,color=COLORS[row["model"][0]],label=["A  Base","B  SFT"][i])
        ax.bar_label(bars,labels=[f"{v:.0%}" for v in vals],padding=3,fontsize=9)
    ax.set_xticks(x,["Outcome ↑","Strict ↑","Critical ↓"])
    ax.set_ylim(0,1.06); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_locator(MultipleLocator(.25));ax.grid(axis="y")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2)
    ax=axes[1]; panel(ax,"(b) Mean V4 reward")
    vals=[float(r["mean_v4_scorable"]) for r in validation]
    bars=ax.bar([0,1],vals,.5,color=[COLORS["A"],COLORS["B"]])
    ax.bar_label(bars,labels=[f"{x:.3f}" for x in vals],padding=4)
    ax.set_xticks([0,1],["A  Base","B  SFT"]); ax.set_ylim(-.20,.18)
    ax.axhline(0,color="#7b8185",lw=.8); ax.grid(axis="y")
    fig.text(.085,.018,"20 fixed validation tasks per model; V4 mean over 16 scorable attempts each.\n"
             "Pre-GRPO validation, not final test performance.", fontsize=9,color="#4c5359")
    save(fig,"sft_validation")

    fig,axes=plt.subplots(2,2,figsize=(10.3,7.3))
    fig.subplots_adjust(left=.09,right=.965,top=.93,bottom=.11,hspace=.58,wspace=.30)
    models=list(MODELS)
    index={r["model"]:r for r in training}
    for ax,key,title,ylim in [(axes[0,0],"v4_admitted","(a) Mean V4 on admitted episodes",(0,.64)),
              (axes[0,1],"critical_all","(b) Confirmed critical violations",(0,35))]:
        panel(ax,title)
        vals=[float(index[m][key]) for m in models]
        bars=ax.bar(range(len(models)), vals,.68,color=[COLORS[m[0]] for m in models],
                    alpha=.90)
        ax.bar_label(bars,labels=[f"{v:.3f}" if key=="v4_admitted" else f"{int(v)}/96" for v in vals],
                     padding=3,fontsize=9)
        ax.set_xticks(range(len(models)),[NAMES[m].replace(" seed ","\ns") for m in models])
        ax.set_ylim(*ylim); ax.grid(axis="y")
    for ax,ms,title in [(axes[1,0],["C_seed1","D_seed1","E_seed1"],"(c) Rollout-round V4, seed 1"),
                         (axes[1,1],["C_seed2","D_seed2"],"(d) Rollout-round V4, seed 2")]:
        panel(ax,title)
        for m in ms:
            rows=sorted((r for r in rounds if r["model"]==m),key=lambda r:int(r["round"]))
            ax.plot([int(r["round"]) for r in rows],
                    [float(r["mean_v4_admitted"]) if r["mean_v4_admitted"]!="" else np.nan for r in rows],
                    color=COLORS[m[0]],marker="o",ms=3,lw=1.4,label=m[0])
        ax.set_xticks([1,3,5,7,9,12]); ax.set_ylim(-1.05,1.08)
        ax.set_xlabel("Rollout round"); ax.grid(axis="y")
        ax.axhline(0,color="#b8babc",lw=.7); ax.legend(loc="lower right",ncol=len(ms),fontsize=9)
    fig.text(.09,.018,"Training rollouts collected before each update. Each round uses different tasks; lines are not fixed-validation curves.",
             fontsize=9,color="#4c5359")
    save(fig,"grpo_training_behavior")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=ROOT)
    p.add_argument("--recompute",action="store_true",help="Read private frozen records and rebuild the new aggregate CSVs.")
    p.add_argument("--rescore",type=Path)
    p.add_argument("--evidence",type=Path,help="Optional historical evidence zip")
    p.add_argument("--historical-root",type=Path)
    a=p.parse_args()
    root=a.project_root
    data=root/"results/public_summary/v1"; figs=root/"docs/figures/carl_v1"
    data.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    training=read_csv(data/"training_metrics.csv")
    if a.recompute:
        validation=validation_rows(a.rescore or root/"results/first_rental/v1/rescore_v1_3/rescore_summary_v1_3.json")
        rounds=round_rows(root,a.evidence,a.historical_root)
        validate_aggregate(rounds,training)
        write_csv(data/"sft_validation_metrics.csv",validation)
        write_csv(data/"grpo_training_round_behavior.csv",rounds)
    else:
        validation=read_csv(data/"sft_validation_metrics.csv")
        rounds=read_csv(data/"grpo_training_round_behavior.csv")
        validate_aggregate(rounds,training)
    render(validation,rounds,training,figs)
    print("Training diagnostics: 2 validation rows and 60 rollout-round rows; four figures saved (2 PNG, 2 PDF).")

if __name__=="__main__":
    main()
