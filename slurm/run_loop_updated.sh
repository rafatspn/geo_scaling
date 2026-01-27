#!/bin/bash

# Copy/paste this job script into a text file and submit with the command:
#    sbatch thefilename
# Job standard output will go to the file slurm-%j.out (where %j is the job ID)

#SBATCH --nodes=1   # Number of nodes to use
#SBATCH --ntasks-per-node=8   # Use 8 processor cores per node 
#SBATCH --time=2-0:0:0   # Walltime limit (DD-HH:MM:SS)
#SBATCH --mem=64G   # Maximum memory per node
#SBATCH --gres=gpu:a100:1   # Required GPU hardware
#SBATCH --job-name="geo_scaling"   # Job name to display in squeue

# LOAD MODULES, INSERT CODE, AND RUN YOUR PROGRAMS HERE

set -euo pipefail

WORKING_DIR=/lustre/hdd/LAS/jannesar-lab/araf/geo_scaling

cd $WORKING_DIR

echo "Working directory: $WORKING_DIR"

CACHE_DIR="$WORKING_DIR/_exp1_cache"

export HF_HOME="$CACHE_DIR/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$HF_HOME/xdg"
export TOKENIZERS_PARALLELISM="false"

mkdir -p "$TRANSFORMERS_CACHE" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME"

source "$WORKING_DIR/env/bin/activate"

if [[ -n "$VIRTUAL_ENV" ]]; then
    echo "Python virtual environment is activated at: $VIRTUAL_ENV"
else
    echo "Python virtual environment is not activated."
fi

OUT_DIR="$WORKING_DIR/output/exp_1"

# MODEL_ID="EleutherAI/pythia-6.9b-deduped"
# MODEL_ID="EleutherAI/pythia-2.8b-deduped"
# MODEL_ID="EleutherAI/pythia-1.4b-deduped"
# MODEL_ID="EleutherAI/pythia-410m-deduped"
MODEL_ID="EleutherAI/pythia-70m-deduped"

REVISIONS=(
  "step0"
  "step128"
  "step512"
  "step1000"
  "step5000"
  "step10000"
  "step20000"
  "step40000"
  "step80000"
  "step143000"
)  

SEQ_LEN="${SEQ_LEN:-2048}"
NUM_BLOCKS="${NUM_BLOCKS:-5000}"
LOSS_BATCH_SIZE="${LOSS_BATCH_SIZE:-1}"
GEOM_BATCH_SIZE="${GEOM_BATCH_SIZE:-1}"
DTYPE="${DTYPE:-bfloat16}"

mkdir -p "$OUT_DIR/per_model"

for REVISION in "${REVISIONS[@]}"; do
  echo "============================================================"
  echo "[$(date)] MODEL=$MODEL_ID  REVISION=$REVISION"
  echo "============================================================"

  python -m scripts.exp_1.main run_one \
  --cache_dir "$CACHE_DIR" \
  --out_dir "$OUT_DIR" \
  --model_id "$MODEL_ID" \
  --revision "$REVISION" \
  --seq_len "$SEQ_LEN" \
  --num_blocks "$NUM_BLOCKS" \
  --loss_batch_size "$LOSS_BATCH_SIZE" \
  --geom_batch_size "$GEOM_BATCH_SIZE" \
  --dtype "$DTYPE"

  echo "[$(date)] DONE: MODEL=$MODEL_ID  REVISION=$REVISION"
done