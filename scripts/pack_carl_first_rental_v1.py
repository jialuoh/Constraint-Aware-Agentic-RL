#!/usr/bin/env python3
"""在 Windows 项目根目录执行，打包首次租卡必需文件。不复制 .venv、历史教师轨迹、密钥。"""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
from run_carl_first_rental_v1 import preflight,REQUIRED_SCRIPTS,REQUIRED_DATA,ROOT,UP,DATA,CONTRACT

def excluded(p):
    lower=p.name.lower()
    return any(x in {".git",".venv","__pycache__",".pytest_cache",".mypy_cache",".cache","node_modules"} for x in p.parts) or lower.startswith(".env") or lower.endswith((".pyc",".pyo",".pem",".key")) or lower in {"credentials.json","secrets.json","token","api_key.txt"}

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    preflight()
    output=a.output.resolve()
    if output.exists():raise FileExistsError("输出压缩包已存在，请改名字或确认后删除旧包")
    # 当前项目中的成功数据及已打补丁的评估器是唯一权威；不要用旧 zip 替代。
    include=[CONTRACT]+[ROOT/"docs/dataset"/x for x in REQUIRED_DATA]
    include += [DATA/x for x in ["sft_train_trajectories_v1.jsonl","sft_train_turns_v1.jsonl","sft_dataset_manifest_v1.json","sft_runtime_profile_v1.json"]]
    include += [ROOT/"scripts"/x for x in REQUIRED_SCRIPTS+["download_carl_model_v1.py","setup_carl_cloud_v1.sh","pack_carl_first_rental_v1.py"]]
    include += [ROOT/"docs/experiments/README_CARL_first_rental_v1.md"]
    # 完整实际 Tau2 源码与 data；保留 pyproject/安装所需根目录文件，不复制 git/虚拟环境/密钥。
    include += [x for x in UP.iterdir() if x.is_file() and (x.name in {"pyproject.toml","setup.py","setup.cfg","MANIFEST.in","uv.lock","requirements.txt","LICENSE","LICENSE.md","README.md","README.rst","README"} or x.name.startswith("requirements"))]
    for directory in (UP/"src",UP/"data"):
        if not directory.is_dir():raise FileNotFoundError(directory)
        include += [x for x in directory.rglob("*") if x.is_file() and not excluded(x.relative_to(ROOT))]
    if not (UP/"pyproject.toml").is_file() and not (UP/"setup.py").is_file():raise FileNotFoundError("缺 Tau2 安装元数据")
    for x in include:
        if not x.is_file():raise FileNotFoundError(x)
        if excluded(x.relative_to(ROOT)):raise ValueError("excluded path "+str(x))
        if x.is_symlink():raise ValueError("不自动跟随符号链接 "+str(x))
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    files=sorted(set(include))
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for f in files:z.write(f,f.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError("zip integrity error")
    tmp.replace(output)
    print("上传包:",output,"files:",len(files),"MiB:",round(output.stat().st_size/2**20,2))
    print("不包含虚拟环境、API key、原始教师轨迹；保留本地原项目所有文件。")
if __name__=="__main__":main()
