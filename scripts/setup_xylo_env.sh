#!/usr/bin/env bash
# Create the conda environment for running the network on the XyloAudio 3 dev
# kit (xylo_accelerated.py, xylo_realtime.py) on Linux.
#
# The versions match the Windows training environment where they matter for
# the numbers -- Python 3.11, numpy 1.26, jax 0.4.38, torch -- and samna is
# pinned to the version rockpool's September 2026 upstream merge requires.
# rockpool is the fork's feature/qat branch, installed editable, because the
# QAT network and its quantization live only there.
#
#   bash scripts/setup_xylo_env.sh                 # env 'birdcalledge-xylo'
#   bash scripts/setup_xylo_env.sh -n myenv -r ~/src/rockpool
#
# Options:
#   -n NAME       environment name (default birdcalledge-xylo)
#   -r DIR        rockpool checkout; cloned there if missing
#                 (default: rockpool next to this repository)
#   -f            remove an existing environment of that name first
#
# It ends with checks: imports, a real (not stub) samna, v16 quantizing to the
# same chip configuration as on Windows (if data/checkpoints has it), and
# whether a dev kit is visible over USB.
set -euo pipefail

ENV_NAME=birdcalledge-xylo
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCKPOOL_DIR="$(dirname "$REPO")/rockpool"
FORCE=0

PYTHON_VERSION=3.11
NUMPY_VERSION=1.26.4
JAX_VERSION=0.4.38
TORCH_VERSION=2.14.1          # CPU build; the chip, not torch, does the work here
SAMNA_VERSION=0.48.6          # rockpool's xylo extra needs >= 0.48.6
ROCKPOOL_URL=https://github.com/danielmk/rockpool.git
ROCKPOOL_BRANCH=feature/qat
ROCKPOOL_MIN_COMMIT=d4d07379  # "Train SynNetQAT in the Xylo chip's own arithmetic (qat_chip_dynamics)"

while getopts "n:r:fh" opt; do
    case $opt in
        n) ENV_NAME=$OPTARG ;;
        r) ROCKPOOL_DIR=$OPTARG ;;
        f) FORCE=1 ;;
        h) sed -n '2,24p' "$0"; exit 0 ;;
        *) exit 2 ;;
    esac
done

say() { printf '\n== %s\n' "$*"; }

command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
eval "$(conda shell.bash hook)"

# -- rockpool ---------------------------------------------------------------
say "rockpool: $ROCKPOOL_DIR ($ROCKPOOL_BRANCH)"
if [ ! -d "$ROCKPOOL_DIR/.git" ]; then
    git clone --branch "$ROCKPOOL_BRANCH" "$ROCKPOOL_URL" "$ROCKPOOL_DIR"
else
    git -C "$ROCKPOOL_DIR" fetch origin
    if [ -n "$(git -C "$ROCKPOOL_DIR" status --porcelain --untracked-files=no)" ]; then
        echo "rockpool has uncommitted changes; commit or set them aside first"; exit 1
    fi
    git -C "$ROCKPOOL_DIR" checkout "$ROCKPOOL_BRANCH"
    git -C "$ROCKPOOL_DIR" merge --ff-only "origin/$ROCKPOOL_BRANCH"
fi
if ! git -C "$ROCKPOOL_DIR" merge-base --is-ancestor "$ROCKPOOL_MIN_COMMIT" HEAD; then
    echo "rockpool $ROCKPOOL_BRANCH does not contain $ROCKPOOL_MIN_COMMIT; wrong remote?"; exit 1
fi
echo "rockpool at $(git -C "$ROCKPOOL_DIR" log --oneline -1)"

# -- environment ------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    if [ "$FORCE" = 1 ]; then
        say "removing the existing environment $ENV_NAME"
        conda env remove -y -n "$ENV_NAME"
    else
        echo "environment $ENV_NAME exists; pass -f to rebuild it or -n for another name"
        exit 1
    fi
fi

say "creating $ENV_NAME (Python $PYTHON_VERSION)"
# sounddevice from conda-forge: it brings PortAudio and finds it, which the
# pip wheel on Linux does not (it looks for a system libportaudio)
conda create -y -n "$ENV_NAME" -c conda-forge "python=$PYTHON_VERSION" pip python-sounddevice
conda activate "$ENV_NAME"
python -m pip install --upgrade pip

say "numerics"
python -m pip install "numpy==$NUMPY_VERSION" scipy pandas matplotlib \
    "jax[cpu]==$JAX_VERSION" "jaxlib==$JAX_VERSION"
python -m pip install "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/cpu

say "audio and data"
python -m pip install soundfile librosa tables

say "samna $SAMNA_VERSION and the Xylo tools"
python -m pip install "samna==$SAMNA_VERSION" xylosim bitstruct packaging

say "rockpool (editable) and birdcalledge (editable)"
# --no-deps: everything rockpool needs is installed above at fixed versions,
# and letting pip resolve its extras could move numpy or samna
python -m pip install --no-deps -e "$ROCKPOOL_DIR"
python -m pip install --no-deps -e "$REPO"

# -- checks -----------------------------------------------------------------
say "checks"
cd "$REPO"
python - <<'EOF'
import warnings
warnings.filterwarnings('ignore', message='.*ported to the v2 API.*')
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')

import numpy, torch, jax, samna, rockpool, sounddevice, soundfile, librosa, tables  # noqa
import birdcalledge
from rockpool.devices.xylo.syns65302 import XyloSamna, XyloMonitor, AFESamna, XyloSim  # noqa
import xylo_deploy as xd

print("versions:", xd.versions())
if str(getattr(samna, '__version__', '')).endswith('stub'):
    sys.exit("samna is a stub build: the dev kit cannot be used")

ckpt = xd.ckpt_dir / xd.CHECKPOINT
try:
    dep = xd.deployment(xd.CHECKPOINT) if ckpt.exists() else None
except ValueError as err:          # the network, not the environment
    print(f"{xd.CHECKPOINT}: {err}")
    dep, ckpt = None, None
if dep is not None:
    got = (dep.meta['threshold_out_int'], dep.settle_steps)
    want = (851, 2560)            # what the Windows environment gives for v18 at 1.126
    print(f"{xd.CHECKPOINT}: readout threshold {got[0]} on the chip, "
          f"{got[1]} settle steps", "-- matches Windows" if got == want else
          f"-- DIFFERS from Windows {want}")
    if got != want:
        sys.exit(1)
elif ckpt is not None:
    print(f"(no {ckpt}; copy it there to check the quantization)")

try:
    board = xd.find_board()
    print("dev kit found:", board)
except Exception as err:
    print("dev kit:", err)
EOF

cat <<EOF

Done. Activate with:   conda activate $ENV_NAME

If the dev kit is plugged in but not found, the USB device may need
permission for your user: check 'lsusb' for the SynSense device and add a
udev rule for its vendor id (see SynSense's samna installation notes),
then unplug and replug the board.
EOF
