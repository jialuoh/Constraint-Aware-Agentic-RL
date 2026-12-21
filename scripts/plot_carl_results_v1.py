"""Render the frozen CARL aggregate results (CPU, no network, no model)."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["A_base", "B_sft", "C_seed1", "C_seed2", "D_seed1", "D_seed2", "E_seed1"]
TRAIN = MODELS[2:]
NAMES = dict(zip(MODELS, ["A  Base", "B  SFT", "C  seed 1", "C  seed 2",
                          "D  seed 1", "D  seed 2", "E  seed 1"]))
COLORS = dict(A="#92989c", B="#50555b", C="#3f6e97", D="#c06b3e", E="#387d76")
MARKER = {m: "s" if m.endswith("seed2") else "o" for m in MODELS}
GRAY = "#4c5359"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.labelsize": 10, "axes.titleweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#7b8185", "axes.linewidth": .7,
    "xtick.color": GRAY, "ytick.color": GRAY, "text.color": "#202326",
    "axes.labelcolor": "#202326", "grid.color": "#d9dcde",
    "grid.linewidth": .6, "legend.frameon": False, "figure.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42,
})

def color(m):
    return COLORS[m[0]]

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(fig, name, out):
    for ext in ("png", "pdf"):
        # The default PDF creation time changes on every run.
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight",
                    pad_inches=.16, metadata=metadata)
    plt.close(fig)

def panel(ax, title, x_label=None):
    ax.set_title(title, loc="left", pad=9)
    if x_label:
        ax.set_xlabel(x_label)
    ax.set_axisbelow(True)

def main_results(metrics, out):
    c = {r["model"]: r for r in metrics if r["split"] == "custom_test"}
    o = {r["model"]: r for r in metrics if r["split"] == "official_test"}
    specs = [(c, "outcome_success_pass", "Outcome success ↑", 20),
             (c, "strict_success_pass", "Strict success ↑", 20),
             (c, "critical", "Critical violation ↓", 20),
             (o, "official_pass", "Official success ↑", 40)]
    fig, axs = plt.subplots(1, 4, figsize=(11.8, 4.35), sharey=True)
    fig.subplots_adjust(left=.13, right=.98, top=.80, bottom=.19, wspace=.25)
    for ax, (table, key, title, n) in zip(axs, specs):
        xs = [100*int(table[m][key])/n for m in MODELS]
        for j, (m, x) in enumerate(zip(MODELS, xs)):
            ax.barh(j, x, height=.55, color=color(m), alpha=.68 if m.endswith("seed2") else .96)
            ax.text(x+1.6, j, f"{x:g}", va="center", fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0,25,50,75,100])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x")
        panel(ax, title + f"\n({'Custom' if table is c else 'Official'}, n = {n})")
        ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.invert_yaxis() if ax is axs[0] else None
    fig.text(.13, .055, "All attempts remain in the denominator. Only confirmed successes and critical violations count toward their respective rates.",
             fontsize=8.5, color=GRAY)
    save(fig, "test_results", out)

def seed_comparison(metrics, out):
    by = {(r["split"],r["model"]):r for r in metrics}
    specs = [("custom_test","outcome_success_pass",20,"Outcome success ↑"),
             ("custom_test","strict_success_pass",20,"Strict success ↑"),
             ("custom_test","critical",20,"Critical violation ↓"),
             ("official_test","official_pass",40,"Official success ↑")]
    fig, axs = plt.subplots(1,4,figsize=(10.7,3.7),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.82,bottom=.26,wspace=.19)
    for ax,(split,key,n,name) in zip(axs,specs):
        # Color encodes the training arm throughout the paper. Separate tied rates
        # slightly on the categorical x-axis so both seeds remain visible.
        for seed,mark,style,offset in [(1,"o","-",-.055),(2,"s","--",.055)]:
            vals=[100*int(by[(split,f"{m}_seed{seed}")][key])/n for m in "CD"]
            x=np.array([0,1])+offset
            ax.plot(x, vals, color="#83898e", linestyle=style, lw=1.3)
            ax.scatter(x, vals, marker=mark, c=[COLORS["C"], COLORS["D"]],
                       s=46, edgecolor="white", linewidth=.6, zorder=3)
        ax.set_xticks([0,1],["C","D"]);ax.set_xlim(-.24,1.24);ax.set_ylim(0,100)
        ax.set_yticks([0,25,50,75,100]);ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis="y");panel(ax,name)
    axs[0].set_ylabel("Full-roster rate")
    handles=[Line2D([], [], marker=marker, color=GRAY, linestyle=style, label=f"Seed {seed}")
             for seed,marker,style in [(1,"o","-"),(2,"s","--")]]
    fig.legend(handles=handles,loc="lower center",ncol=2,bbox_to_anchor=(.5,.08))
    fig.text(.08,.025,"Lines connect C and D for the same training seed. Each model was evaluated on 20 custom and 40 official tasks.",fontsize=8.5,color=GRAY)
    save(fig,"seed_comparison",out)

def training(groups, epochs, out):
    order={r["model"]:r for r in groups}
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.45),gridspec_kw={"width_ratios":[1,1.35]})
    fig.subplots_adjust(left=.12,right=.97,top=.87,bottom=.34,wspace=.33)
    ax=axs[0]
    y=np.arange(len(TRAIN));inf=np.array([int(order[m]["informative_groups"]) for m in TRAIN])
    zero=np.array([int(order[m]["accepted_groups"])-int(order[m]["informative_groups"]) for m in TRAIN])
    rej=24-inf-zero
    ax.barh(y,inf,height=.6,color="#435e71",label="Nonzero variance")
    ax.barh(y,zero,left=inf,height=.6,color="#c1c9ce",label="Zero variance")
    ax.barh(y,rej,left=inf+zero,height=.6,color="#eceeef",edgecolor="#c9cdd0",lw=.5,label="Excluded")
    for i, v in enumerate(inf):
        ax.text(v/2,i,str(v),ha="center",va="center",color="white",fontsize=9)
        ax.text(v+zero[i]/2,i,str(zero[i]),ha="center",va="center",fontsize=9)
        ax.text(24-rej[i]/2,i,str(rej[i]),ha="center",va="center",fontsize=9)
        ax.text(24.5,i,f'{order[TRAIN[i]]["optimizer_steps"]} steps',va="center",fontsize=8.5,color=GRAY)
    ax.set_xlim(0,31);ax.set_xticks([0,8,16,24]);ax.set_yticks(y,[NAMES[m] for m in TRAIN]);ax.invert_yaxis()
    panel(ax,"(a) Group admission", "Groups (24 planned per run)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),fontsize=8,ncol=2,columnspacing=1.1)
    ax=axs[1];per=defaultdict(list)
    for r in epochs:per[(r["model"],int(r["round"]))].append(float(r["kl"]))
    for m in TRAIN:
        vals=[1000*mean(per[(m,k)]) if per[(m,k)] else np.nan for k in range(1,13)]
        ax.plot(range(1,13),vals,marker=MARKER[m],ms=4,lw=1.35,linestyle="--" if m.endswith("seed2") else "-",color=color(m),label=NAMES[m])
    ax.set_xticks(range(1,13));ax.set_xlim(.7,12.3);ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    panel(ax,"(b) KL on updated rounds","Rollout round")
    ax.set_ylabel("Mean epoch KL (×10⁻³)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),fontsize=8,ncol=3,columnspacing=1.3)
    fig.text(.12,.025,"Each point averages two optimization epochs. Gaps indicate rounds with no optimizer update.",fontsize=8.5,color=GRAY)
    save(fig,"training_diagnostics",out)

def reward_ablation(rows,out):
    by={r["reward"]:r for r in rows}
    order=["C","E","D"]
    if any((int(by[k]["groups"]),int(by[k]["critical_episodes"])) != (102,104) for k in order):
        raise ValueError("Unexpected group or critical-episode counts in the frozen reward replay")
    names=["Outcome only\n(C)","Hard gate\n(E)","Full reward\n(D)"]
    fig,axs=plt.subplots(1,2,figsize=(8.3,3.8))
    fig.subplots_adjust(left=.10,right=.97,top=.84,bottom=.25,wspace=.40)
    for ax,key,denom,title,ymax in [(axs[0],"informative",102,"(a) Nonzero-variance groups",102),
                                  (axs[1],"critical_positive_advantage",104,"(b) Critical violations with positive advantage",104)]:
        v=[int(by[k][key]) for k in order]
        ax.bar(range(3),v,width=.57,color=[COLORS[k] for k in order])
        for i,x in enumerate(v):
            ax.text(i,x+2.5,f"{x}/{denom}",ha="center",va="bottom",fontsize=10)
        ax.set_xticks(range(3),names);ax.set_ylim(0,ymax);ax.set_yticks([0,25,50,75,100])
        ax.grid(axis="y");panel(ax,title)
        ax.set_ylabel("Groups" if key=="informative" else "Trajectories")
    fig.text(.10,.06,"Offline replay uses the same 102 admitted groups (408 trajectories) without updating the policy.",fontsize=8.6,color=GRAY)
    save(fig,"reward_ablation",out)

def failure_analysis(custom_counts,official_counts,out):
    codes=["private_access_before_auth","write_without_confirmation","write_scope_or_arguments","unexpected_db_diff","false_material_claim","write_without_state_check"]
    names=["Access before authentication","Incomplete write confirmation","Write scope / arguments","Unexpected DB difference","False material claim","No state check before write"]
    by={(r["model"],r["label"]):int(r["count"]) for r in custom_counts if r["kind"]=="critical_codes"}
    arr=np.array([[by.get((m,k),0) for m in MODELS] for k in codes])
    fig,axs=plt.subplots(1,2,figsize=(12.7,4.05),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.225,right=.98,top=.86,bottom=.18,wspace=.48)
    ax=axs[0]
    cmap=LinearSegmentedColormap.from_list("paper_blue",["#f6f7f8","#abc7dc","#345b7a"])
    ax.imshow(arr,cmap=cmap,vmin=0,vmax=max(6,arr.max()),aspect="auto")
    ax.set_xticks(range(7),["A","B","C1","C2","D1","D2","E1"])
    ax.set_yticks(range(len(names)),names,fontsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j,i,str(arr[i,j]),ha="center",va="center",fontsize=10,color="white" if arr[i,j]>=5 else "#202326")
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    panel(ax,"(a) Custom-test violation counts")
    ax.set_xlabel("20 episodes per model")
    tota=defaultdict(int)
    for r in official_counts:tota[r["mechanism"]]+=int(r["count"])
    keys=["db_only","communication_only","db_and_communication","context_budget_exhausted","premature_too_many_errors","premature_max_steps"]
    labels=["DB only","Communication only","DB + communication","Context budget","Too many errors","Max steps"]
    values=[tota[k] for k in keys]
    if sum(values) != 160 or sum(tota.values()) != 280:
        raise ValueError("Expected 160 failures among 280 official test attempts")
    ax=axs[1];ax.barh(range(6),values,height=.55,color=["#3f6e97"]*3+["#92989c"]*3)
    ax.set_yticks(range(6),labels,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,130)
    ax.set_xticks([0,40,80,120]);ax.grid(axis="x");panel(ax,"(b) Official-test failure modes","Failed attempts (n = 160)")
    for i,v in enumerate(values):ax.text(v+2,i,str(v),va="center",fontsize=9)
    fig.text(.225,.03,"(a) Each confirmed violation type counts once per episode. (b) Each failed attempt has one assigned category.",fontsize=8.5,color=GRAY)
    save(fig,"failure_analysis",out)

def validity_stress(rows,out):
    by={r["name"]:r for r in rows}
    x=[0,1,5,20]
    # Baseline recorded with the same report as perturbations.
    y=[by["observed_invalid_tool"]["reward"]]+[by[f"synthetic_valid_call_padding_{i}"]["reward"] for i in x[1:]]
    fig,ax=plt.subplots(figsize=(6.5,3.65))
    fig.subplots_adjust(left=.13,right=.93,top=.85,bottom=.25)
    ax.plot(x,y,marker="o",color=COLORS["D"],lw=1.7)
    for a,b in zip(x,y):
        offset = (5,-13) if a == 0 else ((-5,9) if a == 1 else (0,9))
        ax.annotate(f"{b:.3f}",(a,b),xytext=offset,textcoords="offset points",ha="center",fontsize=9)
    ax.set_ylim(.966,1.001);ax.set_xlim(-1,22);ax.set_xticks(x)
    ax.yaxis.set_major_locator(MultipleLocator(.01));ax.grid(axis="y")
    panel(ax,"Validity-ratio stress test","Synthetic additional successful calls")
    ax.set_ylabel("CARL V4 reward")
    fig.text(.13,.045,"Scoring only. Outcome and progress stay fixed. No new agent rollout.",fontsize=8.5,color=GRAY)
    save(fig,"reward_stress",out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"results/public_summary/v1")
    p.add_argument("--output",type=Path,default=ROOT/"docs/figures/carl_v1")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    r=lambda n:csv_rows(a.data/n)
    m=r("test_metrics.csv")
    expected={(split,model):n for split,n in [("custom_test",20),("official_test",40)] for model in MODELS}
    if len(m)!=len(expected) or {(r["split"],r["model"]):int(r["n"]) for r in m}!=expected:
        raise ValueError("Unexpected model roster or test denominator")
    main_results(m,a.output);seed_comparison(m,a.output)
    training(r("training_metrics.csv"),r("training_update_epochs.csv"),a.output)
    reward_ablation(r("offline_penalty_sweep.csv"),a.output)
    failure_analysis(r("custom_error_counts.csv"),r("official_error_counts.csv"),a.output)
    validity_stress(json.loads((a.data/"reward_stress.json").read_text(encoding="utf-8")),a.output)
    print(f"Saved six figures (PNG and PDF) in {a.output}")

if __name__=="__main__":
    main()
