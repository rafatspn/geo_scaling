#!/bin/bash

# Copy/paste this job script into a text file and submit with the command:
#    sbatch thefilename
# Job standard output will go to the file slurm-%j.out (where %j is the job ID)

#SBATCH --nodes=1   # Number of nodes to use
#SBATCH --ntasks-per-node=8   # Use 8 processor cores per node 
#SBATCH --time=0-1:0:0   # Walltime limit (DD-HH:MM:SS)
#SBATCH --mem=64G   # Maximum memory per node
#SBATCH --gres=gpu:a100:1   # Required GPU hardware
#SBATCH --job-name="scaling_fit"   # Job name to display in squeue

# LOAD MODULES, INSERT CODE, AND RUN YOUR PROGRAMS HERE

set -euo pipefail

WORKING_DIR=/lustre/hdd/LAS/jannesar-lab/araf/geo_scaling

cd $WORKING_DIR

echo "Working directory: $WORKING_DIR"

CACHE_DIR="$WORKING_DIR/_exp1_cache"

source "$WORKING_DIR/env/bin/activate"

if [[ -n "$VIRTUAL_ENV" ]]; then
    echo "Python virtual environment is activated at: $VIRTUAL_ENV"
else
    echo "Python virtual environment is not activated."
fi

OUT_DIR="$WORKING_DIR/output/exp_1"
PCA_DIM="${PCA_DIM:-32}"
TARGET_MODE="${TARGET_MODE:-residual}"
SIZE_HOLDOUT="${SIZE_HOLDOUT:-70m,2.8b}"
TIME_HOLDOUT_FRAC="${TIME_HOLDOUT_FRAC:-0.3}"

python -m scripts.exp_1.main fit \
  --cache_dir "$CACHE_DIR" \
  --out_dir "$OUT_DIR" \
  --target_mode "$TARGET_MODE" \
  --pca_dim "$PCA_DIM" \
  --size_holdout "$SIZE_HOLDOUT" \
  --time_holdout_frac "$TIME_HOLDOUT_FRAC"
