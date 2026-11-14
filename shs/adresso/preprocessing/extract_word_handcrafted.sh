#!/bin/bash
#SBATCH --job-name=word_handcrafted
#SBATCH -A veu
#SBATCH -p veu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16GB
#SBATCH --ntasks=1
#SBATCH --time=02:00:00

# Per-word handcrafted acoustic features (CPU only) for packaged CTC word embeddings.
# Submit from the repository root (sbatch keeps it as the working directory):
#   sbatch --output=<log> shs/adresso/preprocessing/extract_word_handcrafted.sh \
#     --embeddings_dir <.../train/embeddings> --output_dir <new directory>
# Extra arguments are passed to utils/extract_word_handcrafted_features.py (see --help).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export TMPDIR=/tmp
export PYTHONDONTWRITEBYTECODE=1
# One thread per worker process; parallelism comes from --workers.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# librosa's numba kernels are compiled per CPU type; keep that cache on the node's
# local disk so parallel workers do not contend for files in the shared .venv.
export NUMBA_CACHE_DIR="/tmp/numba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$NUMBA_CACHE_DIR"
trap 'rm -rf "$NUMBA_CACHE_DIR"' EXIT
echo "Host: $(hostname)  Repo: $(pwd)  Commit: $(git rev-parse --short HEAD)"

# The environment's python is called directly so no node rebuilds the shared .venv.
.venv/bin/python -u utils/extract_word_handcrafted_features.py \
  --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
