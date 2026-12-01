#!/bin/bash -l
#SBATCH --job-name=gap_physval
#SBATCH --partition=sumo
#SBATCH --account=sumo
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --mem=100G
#SBATCH --output=logs/gap_physval_%j.out
#
# Physical-validation tests for a GAP potential through LAMMPS `pair_style quip`
# (--backend quip, or --method quip for elastic_constants / phonon_dispersion; see
# src/utils/lammps_pair.py). Runs one or more tests in sequence, each with its own default
# output directory results/tests/<xml stem>/<test>/ (e.g. results/tests/Ge-train_v1/...).
#
# Usage (from the repository root, so logs/ resolves):
#   sbatch scripts/submit_physical_validation_quip.sh <pot.xml> <test>[,<test>...] [extra args...]
#   sbatch scripts/submit_physical_validation_quip.sh ../Ge-train_v1.xml energy_volume,elastic_constants
#   sbatch scripts/submit_physical_validation_quip.sh ../Ge-train_v1.xml vacancy_migration --a0 5.7585
# <test> = script name in src/physical_validation/ without .py. Extra args go to every test.
# The LAMMPS command defaults to "srun --mpi=pmix --exact -n $SLURM_NTASKS lmp"
# (override with LAMMPS_QUIP_CMD=... or --lammps "...").
#
# Environment: QUIP_ENV (LAMMPS+QUIP modules/PATH) and PYTHON (ase, phonopy, matplotlib, yaml).

set -eo pipefail

REPO_ROOT="${REPO_ROOT:-/scratch/phys/t30429_nume-dft-ml/04-Ruoyan/03-Paper3/03-TrainGAP/MTP4Ge}"
QUIP_ENV="${QUIP_ENV:-/scratch/phys/t30429_nume-dft-ml/04-Ruoyan/03-Paper3/03-TrainGAP/eval_Ge-train_v1/env.sh}"
PYTHON="${PYTHON:-$HOME/.conda/envs/ovito-env/bin/python}"

POT="$(realpath "${1:?usage: $0 <pot.xml> <test>[,<test>...] [args]}")"
TESTS="${2:?usage: $0 <pot.xml> <test>[,<test>...] [args]}"
shift 2

cd "$REPO_ROOT"
mkdir -p logs
source "$QUIP_ENV"
set -u
export PYTHONUNBUFFERED=1   # progress visible in the log
export PYTHONUTF8=1 LC_ALL=C.UTF-8 LANG=C.UTF-8   # batch nodes default to an ASCII locale
export PYTHONFAULTHANDLER=1   # Python traceback on segfault

# --method instead of --backend for these two scripts
declare -A FLAG=([elastic_constants]="--method" [phonon_dispersion]="--method")

echo "=== GAP physical validation (LAMMPS pair_style quip) ==="
echo "  Job ID    : ${SLURM_JOB_ID:-local}   Node: $(hostname)   tasks: ${SLURM_NTASKS:-?}"
echo "  Potential : $POT"
echo "  Tests     : $TESTS"
echo "  Extra args: $*"
date

status=0
for t in ${TESTS//,/ }; do
    echo; echo "##### $t  ($(date +%T))"
    if ! env -u PYTHONPATH -u PYTHONHOME "$PYTHON" "src/physical_validation/$t.py" \
            --pot "$POT" "${FLAG[$t]:---backend}" quip "$@"; then
        echo "##### $t FAILED"; status=1
    fi
done
echo; echo "=== Done (status $status) ==="; date
exit $status
