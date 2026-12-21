#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# 使用 AutoDL 自带 CUDA PyTorch 的 Python，不自动重装 torch。
python - <<'PY'
import sys, torch
print(sys.version)
print("Existing PyTorch:",torch.__version__,"CUDA build:",torch.version.cuda)
assert sys.version_info >= (3,11), "使用 Python 3.11/3.12 的 PyTorch 镜像（若 Tau2 要求 3.12，以 pyproject 为准）"
assert torch.version.cuda is not None, "请选 CUDA PyTorch 镜像"
PY
if [ ! -d .venv ]; then
  python -m venv --system-site-packages .venv
fi
source .venv/bin/activate
mkdir -p logs/first_rental/v1
# 4.51 以下不支持 Qwen3；使用固定可复现版本。
python -m pip install -e ./_upstream/tau2-bench-verified \
    "transformers==4.55.4" "peft==0.17.1" "accelerate==1.10.1" \
    "huggingface_hub>=0.34,<1.0" 2>&1 | tee -a logs/first_rental/v1/install.log
python - <<'PY' 2>&1 | tee -a logs/first_rental/v1/environment.log
import sys,torch,transformers,peft,accelerate
from transformers import Trainer
from tau2.domains.retail.environment import get_environment
print("Python",sys.version,"Torch",torch.__version__,"Transformers",transformers.__version__,"PEFT",peft.__version__,"Accelerate",accelerate.__version__)
print("CUDA available",torch.cuda.is_available())
print("Retail tools",len(get_environment().get_tools()))
PY
python -m pip freeze > logs/first_rental/v1/pip_freeze.txt
