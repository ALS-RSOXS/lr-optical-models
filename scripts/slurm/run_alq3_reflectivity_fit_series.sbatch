#!/bin/bash
#SBATCH --job-name=alq3-fit-series
#SBATCH --account=TODO_NERSC_ACCOUNT
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# NERSC Perlmutter CPU job for the greedy AIC-driven reflectivity fit series
# (scripts/run_alq3_reflectivity_fit_series.py). Requests one full CPU node
# (128 physical cores on a Perlmutter CPU node) and hands all of them to the
# per-step differential_evolution population via --workers.
#
# Submit from the repo root:
#   sbatch scripts/slurm/run_alq3_reflectivity_fit_series.sbatch
#
# Override the fit-series CLI flags (e.g. --max-peaks, --patience, --popsize)
# by exporting FIT_SERIES_ARGS before submitting:
#   FIT_SERIES_ARGS="--max-peaks 8 --patience 2" sbatch scripts/slurm/run_alq3_reflectivity_fit_series.sbatch

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

# One MPI-less task; let differential_evolution's process pool use the whole
# node instead of the OS scheduler fighting it over threads per worker.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

WORKERS="${SLURM_CPUS_PER_TASK:-128}"
ARGS="${FIT_SERIES_ARGS:---force}"

echo "job ${SLURM_JOB_ID} on ${SLURMD_NODENAME:-unknown}, workers=${WORKERS}"
echo "args: ${ARGS}"

srun --cpu-bind=cores uv run python scripts/run_alq3_reflectivity_fit_series.py \
    --workers "${WORKERS}" \
    ${ARGS}
