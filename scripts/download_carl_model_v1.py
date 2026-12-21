#!/usr/bin/env python3
"""固定 Qwen3-4B-Instruct-2507 的仓库版本；下载可断点续用。"""
import argparse,json,os
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True);p.add_argument("--tokenizer-only",action="store_true")
    p.add_argument("--revision",default=None);a=p.parse_args()
    repo="Qwen/Qwen3-4B-Instruct-2507"
    a.output.mkdir(parents=True,exist_ok=True)
    marker=a.output/"carl_model_source.json"
    if marker.exists():
        info=json.loads(marker.read_text())
        if info["repo_id"]!=repo or (a.revision and a.revision!=info["revision"]):raise ValueError("模型目录已有不同仓库/版本")
        revision=info["revision"]
    else:
        if any(a.output.iterdir()):raise ValueError("模型目录已有未确认文件，另建目录避免混淆模型")
        revision=HfApi().model_info(repo,revision=a.revision or "main").sha
        if not revision:raise ValueError("无法固定模型 commit")
        marker.write_text(json.dumps({"repo_id":repo,"revision":revision},indent=2),encoding="utf-8")
    patterns=["config.json","generation_config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt",
              "special_tokens_map.json","chat_template.jinja","added_tokens.json"]
    if not a.tokenizer_only:patterns+=["*.safetensors","*.safetensors.index.json"]
    snapshot_download(repo_id=repo,revision=revision,local_dir=str(a.output),allow_patterns=patterns)
    if not (a.output/"config.json").is_file() or not (a.output/"tokenizer_config.json").is_file():raise RuntimeError("下载不完整")
    if not a.tokenizer_only:
        index=a.output/"model.safetensors.index.json"
        shards=set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        if not all((a.output/s).is_file() for s in shards):raise RuntimeError("缺少权重分片")
    print("Model ready",repo,revision,a.output,"tokenizer_only",a.tokenizer_only)
if __name__=="__main__":main()
