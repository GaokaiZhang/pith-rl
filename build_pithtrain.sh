#!/bin/bash
# Build the environment for slime with the PithTrain backend in .venv: PithTrain and its dependencies,
# SGLang with slime's patches, and slime, all in one interpreter. Run it on a compute node inside the
# CUDA 13 container, with git and uv on PATH.

set -euo pipefail

SLIME_DIR=${SLIME_DIR:-$(cd "$(dirname "$0")" && pwd)}; PITHTRAIN_DIR=${PITHTRAIN_DIR:-$HOME/pith-train}; VENV=${VENV:-$SLIME_DIR/.venv}
SP=$VENV/lib/python3.12/site-packages
SGLANG_VERSION=1.0.1
SGLANG_ROUTER_WHEEL=https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-9daabcd/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl
# The DeepGEMM revision PithTrain pins in its pyproject.
DEEPGEMM_REV=$(sed -n 's/^deep-gemm = { git = "[^"]*", rev = "\([0-9a-f]*\)" }$/\1/p' $PITHTRAIN_DIR/pyproject.toml)
[ -n "$DEEPGEMM_REV" ] || { echo "no deep-gemm revision in $PITHTRAIN_DIR/pyproject.toml"; exit 1; }
export VIRTUAL_ENV=$VENV XDG_CACHE_HOME=$SLIME_DIR/.cache UV_CACHE_DIR=$SLIME_DIR/.cache/uv

# pithtrain and its dependencies, torch 2.15 from the cu132 index among them. pith-train commits no
# lock, so uv resolves one into the checkout; --active installs into VENV instead of pith-train/.venv.
# This step prunes, so it runs first.
uv venv $VENV --python 3.12 --clear
uv sync --directory $PITHTRAIN_DIR --active

# SGLang and slime's dependencies. torch==2.15.0 is already satisfied by PithTrain's 2.15.0+cu132,
# so it stays; the cu132 index supplies the torchvision, torchaudio and torchcodec builds for it.
uv pip install "sglang==$SGLANG_VERSION" -r $SLIME_DIR/requirements-pithtrain.txt --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match

# SGLang's sgl-deep-gemm also installs a top-level deep_gemm package and overwrites PithTrain's.
# Remove it and rebuild DeepSeek's, which SGLang also imports cleanly.
uv pip uninstall sgl-deep-gemm
rm -rf $SP/deep_gemm $SP/deep_gemm-*.dist-info
DG_FORCE_BUILD=1 DG_USE_LOCAL_VERSION=0 uv pip install --reinstall-package deep-gemm "deep-gemm @ git+https://github.com/deepseek-ai/DeepGEMM@$DEEPGEMM_REV" --no-build-isolation-package deep-gemm

# slime's fork of the router, then slime itself. --no-deps suppresses the full requirements.txt
# union that slime declares, which would pull back everything requirements-pithtrain.txt leaves out.
# It also skips the router's own dependencies: SGLang brings them all but orjson, which
# requirements-pithtrain.txt names.
uv pip install $SGLANG_ROUTER_WHEEL --force-reinstall --no-deps
uv pip install -e $SLIME_DIR --no-deps

# slime's SGLang patches, applied to a source clone at the matching tag as docker/Dockerfile does,
# then copied over the installed package. Last, so no install step overwrites them.
SRC=$XDG_CACHE_HOME/sglang-src-v$SGLANG_VERSION
[ -d $SRC/.git ] || git clone --depth 1 --branch v$SGLANG_VERSION https://github.com/sgl-project/sglang.git $SRC
git -C $SRC reset --hard && git -C $SRC clean -xfd
for patch in $SLIME_DIR/docker/patch/v$SGLANG_VERSION/*.patch; do git -C $SRC apply $patch; done
git -C $SRC add -A python/sglang
git -C $SRC diff --cached --name-only -- python/sglang | while read -r f; do cp -f $SRC/$f $SP/${f#python/}; done
find $SP/sglang -name __pycache__ -type d -prune -exec rm -rf {} +

# The patch is in place and both stacks import from one interpreter.
$VENV/bin/python - <<'EOF'
import inspect

import deep_gemm, pithtrain, sglang, sglang_router, torch
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang_router.launch_router import RouterArgs
from slime.backends.pithtrain_utils.actor import PithTrainRayActor
from slime.rollout.rm_hub.math_utils import grade_answer_verl

assert "torch.cuda.synchronize()" in inspect.getsource(weight_updater)
assert "slime" in sglang_router.__version__
assert grade_answer_verl(r"\boxed{4}", "4")
print(f"OK torch={torch.__version__} sglang={sglang.__version__}")
EOF
