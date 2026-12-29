#!/usr/bin/env bash
# Install the main environment in the active Python: PYTHON=.venv/bin/python bash requirements/install_main.sh
set -euo pipefail
PYTHON="${PYTHON:-python}"
cd "$(dirname "$0")/.."
WORKDIR="${CTFM_WORKDIR:-.}"
CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu121}"

"$PYTHON" -m pip install --upgrade pip "setuptools>=70" wheel ninja packaging
"$PYTHON" -m pip install numpy==1.26.4
"$PYTHON" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url "$CUDA_INDEX"
"$PYTHON" -m pip install transformers==4.46.3
"$PYTHON" -m pip install --no-build-isolation causal-conv1d==1.5.0.post8 mamba-ssm==2.2.4
"$PYTHON" -m pip install --no-build-isolation -r requirements/main.txt

# COLIPRI needs timm 1.0.22 and TANGERINE 0.9.16: the first is kept in a separate folder.
"$PYTHON" -m pip install --upgrade --no-deps --target "$WORKDIR/external/colipri/deps" timm==1.0.22

"$PYTHON" -c "import torch, causal_conv1d, mamba_ssm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
