#!/bin/bash -l
# Run once on the login node: installs three separate environments and downloads the weights.
# One failing model does not stop the others. Safe to run again.
set -uo pipefail
cd "$(dirname "$0")"
module load python/3.12-base 2>/dev/null || true
if ! curl -sIm 15 https://pypi.org >/dev/null; then export http_proxy=http://proxy.nhr.fau.de:80 https_proxy=http://proxy.nhr.fau.de:80; fi
export PIP_CACHE_DIR="${TMPDIR:-/tmp}/pip_$USER" HF_HOME="$PWD/hf" CACHED_PATH_CACHE_ROOT="${TMPDIR:-/tmp}/cached_$USER" FAIRCHEM_CACHE_DIR="$PWD/weights/uma"
mkdir -p weights
env_make() { d=$1; shift; [ -f "$d/ok" ] && return 0; python3 -m venv "$d" && "$d/bin/pip" install -q --upgrade pip && "$d/bin/pip" install -q "$@" && touch "$d/ok" || echo "PROBLEM: environment $d was not installed"; }
echo "1/3 Orb, AceFF, MACE";  env_make envA "torch==2.8.0" "orb-models==0.7.0" "torchmd-net==3.1.1" "mace-torch==0.3.17" huggingface_hub "https://github.com/WillBaldwin0/graph_electrostatics/archive/e0eb8945c21e203656f4e0bbece5d1da488b6753.zip"
echo "2/3 DPA4";              env_make envC "deepmd-kit[torch]==3.2.2" ase huggingface_hub
echo "3/3 UMA";               env_make envB "fairchem-core==2.27.0"
echo "Downloading weights"
[ -f envA/ok ] && envA/bin/python - <<'P'
import urllib.request, os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
W = Path("weights")
def attempt(n, f):
    try: f(); print("ok      ", n, flush=True)
    except Exception as e: print("PROBLEM ", n, type(e).__name__, str(e)[:200].replace("\n", " "), flush=True)
def url(name, u):
    t = W / name / u.split("/")[-1]; t.parent.mkdir(exist_ok=True)
    if not t.exists(): urllib.request.urlretrieve(u, str(t) + ".part"); os.rename(str(t) + ".part", t)
F = "https://github.com/ACEsuit/mace-foundations/releases/download/"
for s in "SML": attempt(f"MACE-POLAR-{s}", lambda: url(f"MACE-POLAR-{s}", F + f"mace_polar_1/MACE-POLAR-1-{s}.model"))
attempt("MACE-OMOL", lambda: url("MACE-OMOL", F + "mace_omol_0/MACE-omol-0-extra-large-1024.model"))
attempt("MACE-OFF23", lambda: url("MACE-OFF23", "https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_large.model"))
for v in ("1.0", "1.1", "2.0"): attempt(f"AceFF-{v}", lambda: snapshot_download(f"Acellera/AceFF-{v}", local_dir=W / f"AceFF-{v}", allow_patterns=["*.ckpt"]))
attempt("DPA4-OMol", lambda: snapshot_download("deepmodelingcommunity/DPA4-OMol", local_dir=W / "DPA4-OMol", allow_patterns=["*Air*.pt", "*Plus*.pt"]))
def orb(k):
    import inspect
    from cached_path import cached_path
    from orb_models.forcefield import pretrained
    t = W / "orb" / f"{k}.ckpt"; t.parent.mkdir(exist_ok=True)
    if not t.exists(): shutil.copy(cached_path(inspect.signature(getattr(pretrained, k)).parameters["weights_path"].default), t)
attempt("OrbMol", lambda: orb("orb_v3_conservative_omol")); attempt("OrbMol-v2", lambda: orb("orbmol_v2"))
P
[ -f envB/ok ] && envB/bin/python - <<'P'
from fairchem.core.calculate import pretrained_mlip as p
for n in ("uma-s-1p2p1", "uma-m-1p1", "esen-sm-conserving-all-omol"):
    try: p.pretrained_checkpoint_path_from_name(n); p.get_reference_energies(n, "atom_refs"); print("ok      ", n, flush=True)
    except Exception as e: print("no access", n, "(needs an approved Hugging Face login, see README.md; the other models work without it)", type(e).__name__, flush=True)
P
rm -rf "$PIP_CACHE_DIR"; du -sh . | cut -f1
echo "SETUP FINISHED. Now run: sbatch screen.job"
