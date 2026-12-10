#!/bin/bash
# Python 3.11 venv with the test environment's pinned packages plus what data building and training need.
#   bash code/setup_env.sh            (from the project root; needs uv: https://docs.astral.sh/uv/)
set -euo pipefail
uv venv --python 3.11 .venv
PY=.venv/bin/python
# CUDA 12.9 wheels (the servers' driver is CUDA 12.2+; pick the torch index matching your driver)
uv pip install --python $PY --index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match "torch==2.11.0+cu129" \
  "https://github.com/vllm-project/vllm/releases/download/v0.25.1/vllm-0.25.1+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
uv pip install --python $PY -r code/requirements.txt
$PY -c "import torch, transformers, peft, vllm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__)"
