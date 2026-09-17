#!/bin/bash
#SBATCH --job-name=alq3-fit-series
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Slurm job for the greedy AIC-driven reflectivity fit series
# (scripts/run_alq3_reflectivity_fit_series.py). Portable across a personal
# single-node Slurm install and an HPC allocation: --exclusive claims every
# core on the node (Slurm has no "all cpus" value for --cpus-per-task), and
# the runtime WORKERS calc below reads SLURM_CPUS_ON_NODE, falling back to
# `nproc` if that's unset (e.g. running the script directly, no sbatch).
#
# On an HPC cluster (NERSC, Lawrencium, ...) add whatever --account,
# --qos/--partition, and --constraint your site requires at submit time,
# e.g.:
#   sbatch --account=XYZ --qos=regular --constraint=cpu \
#       scripts/slurm/run_alq3_reflectivity_fit_series.sbatch
# Those flags are intentionally omitted here since a personal workstation's
# Slurm install has no such accounts/QOS/constraints configured.
#
# Submit from the repo root:
#   sbatch scripts/slurm/run_alq3_reflectivity_fit_series.sbatch
#
# Override the fit-series CLI flags (e.g. --max-peaks, --patience, --popsize)
# by exporting FIT_SERIES_ARGS before submitting:
#   FIT_SERIES_ARGS="--max-peaks 8 --patience 2" sbatch scripts/slurm/run_alq3_reflectivity_fit_series.sbatch
#
# To leave headroom on a shared desktop instead of claiming the whole
# machine, edit the #SBATCH lines above: drop --exclusive and add
# --cpus-per-task=N; WORKERS below picks up SLURM_CPUS_PER_TASK when set.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

# One MPI-less task; let differential_evolution's process pool use the whole
# allocation instead of the OS scheduler fighting it over threads per worker.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

WORKERS="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
ARGS="${FIT_SERIES_ARGS:---force}"

echo "job ${SLURM_JOB_ID:-local} on ${SLURMD_NODENAME:-$(hostname)}, workers=${WORKERS}"
echo "args: ${ARGS}"

srun --cpu-bind=cores uv run python scripts/run_alq3_reflectivity_fit_series.py \
    --workers "${WORKERS}" \
    ${ARGS}
