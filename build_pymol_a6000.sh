#!/usr/bin/env bash
set -euo pipefail

cd ~/pymol-open-source-cuda
source venv/bin/activate
cd pymol-open-source_my

python -m pip install -v . \
    -C vmd-plugins=no \
    -C use-cuda=yes \
    -C cuda-architectures=86-real \
    2>&1 | tee ../build_cuda.log
