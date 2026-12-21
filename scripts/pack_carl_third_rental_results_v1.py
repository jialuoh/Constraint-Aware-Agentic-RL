#!/usr/bin/env python3
"""按项目相对路径返回第三次租卡工件，默认轻量分析；不打包旧实验或基座/API密钥。"""
import argparse,tarfile
from pathlib import Path
from carl_grpo_core_v1 import read,sha,adapter_signature
from run_carl_third_rental_v1 import OUT,LOG,PLAN,SUCCESS,load_plan

def select_files(kind):
    parent,ext=load_plan()
    suite=OUT/"third_rental"/"suite_summary.json"
    d=read(suite)
    if not d["completed"] or d["total_attempted_episodes"]!=288 or [r["run"] for r in d["runs"]]!=list(SUCCESS):
        raise ValueError("训练尚未全部完成；不能称为完整归档")
    common={suite,PLAN,Path("docs/experiments/carl_grpo_plan_v1.json"),
            Path("docs/experiments/README_CARL_third_rental_v1.md")}
    common.update(Path(p) for p in ext["new_source_sha256"])
    user_files=set(common)
    for r in d["runs"]:
        root=OUT/r["run"];sp=root/"run_summary.json"
        if sha(sp)!=r["summary_sha256"]:raise ValueError("run summary changed")
        user_files.add(sp);user_files.add(root/"launch.json")
        final=Path(r["final_actor"]).resolve()
        if adapter_signature(final)!=r["final_adapter_signature"]:raise ValueError("final adapter changed")
        if kind=="final":
            # 无更新时引用原 SFT，不重复打包；结果摘要保留原始路径和哈希。
            if r["actor_updated"]:
                if not final.is_relative_to(root.resolve()):raise ValueError("final adapter path mismatch")
                user_files.update(f.relative_to(Path.cwd()) for f in final.rglob("*") if f.is_file())
            continue
        for f in root.rglob("*"):
            if not f.is_file():continue
            if ".partial" in str(f):raise ValueError("unexpected partial checkpoint")
            if kind=="analysis" and (f.suffix in (".safetensors",".pt",".bin") or f.name=="service_capture.jsonl"):
                continue
            user_files.add(f)
        user_files.update(f for f in (LOG/r["run"]).rglob("*") if f.is_file())
    user_files.update(f for f in (LOG/"third_rental").rglob("*") if f.is_file())
    log=LOG/"third_rental_all.log"
    if log.is_file():user_files.add(log)
    for f in user_files:
        if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(Path.cwd()) or f.is_absolute():
            raise ValueError("archive must contain regular relative project files: "+str(f))
    return sorted(user_files)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=["analysis","final","full"],default="analysis")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    f=a.output.resolve();tmp=f.with_name(f.name+".partial")
    if f.exists() or tmp.exists():raise FileExistsError(f)
    files=select_files(a.kind)
    f.parent.mkdir(parents=True,exist_ok=True)
    print("Archive",a.kind,"files",len(files),"uncompressed GiB",sum(x.stat().st_size for x in files)/2**30,flush=True)
    # 压缩完成并关闭后才对最终路径发布，避免传输边压缩的文件。
    with tarfile.open(tmp,"w:gz",compresslevel=3) as tar:
        for x in files:tar.add(x,arcname=x.as_posix(),recursive=False)
    tmp.replace(f)
    print("SAVED",f,"bytes",f.stat().st_size,"SHA256",sha(f),flush=True)
if __name__=="__main__":main()
