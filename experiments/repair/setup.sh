#!/bin/bash -l
# Run once on the login node: installs the software and downloads the 12 AIMNet2 checkpoints.
set -euo pipefail
cd "$(dirname "$0")"
module load python/3.12-base 2>/dev/null || true
if ! curl -sIm 15 https://pypi.org >/dev/null; then export http_proxy=http://proxy.nhr.fau.de:80 https_proxy=http://proxy.nhr.fau.de:80; fi
[ -x venv/bin/python ] || python3 -m venv venv
export PIP_CACHE_DIR="${TMPDIR:-/tmp}/pip_$USER"
venv/bin/pip install --upgrade pip
venv/bin/pip install "torch==2.10.0" "aimnet[ase]==0.2.6" "warp-lang==1.20.1" "nvalchemi-toolkit-ops==0.6.0"
export AIMNET_CACHE_DIR="$PWD/weights"
venv/bin/python - <<'P'
from aimnet.calculators.model_registry import get_model_path
for f in ("rxn", "nse", "wb97m-d3"):
    for i in range(4): print("ok", get_model_path(f"aimnet2-{f}_{i}"))
P
rm -rf "$PIP_CACHE_DIR"
echo "SETUP FINISHED. Now run: sbatch repair.job"
