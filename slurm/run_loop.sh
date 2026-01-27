#!/bin/bash

# Copy/paste this job script into a text file and submit with the command:
#    sbatch thefilename
# Job standard output will go to the file slurm-%j.out (where %j is the job ID)

#SBATCH --nodes=1   # Number of nodes to use
#SBATCH --ntasks-per-node=8   # Use 8 processor cores per node 
#SBATCH --time=1-0:0:0   # Walltime limit (DD-HH:MM:SS)
#SBATCH --mem=64G   # Maximum memory per node
#SBATCH --gres=gpu:a100:1   # Required GPU hardware
#SBATCH --job-name="geo_scaling"   # Job name to display in squeue

# LOAD MODULES, INSERT CODE, AND RUN YOUR PROGRAMS HERE

set -euo pipefail

WORKING_DIR=/lustre/hdd/LAS/jannesar-lab/araf/geo_scaling
cd "$WORKING_DIR"
echo "Working directory: $WORKING_DIR"

# -------------------------
# Model list (ONE model per job)
# -------------------------
MODELS=(
  "EleutherAI/pythia-6.9b-deduped"
  "EleutherAI/pythia-2.8b-deduped"
  "EleutherAI/pythia-1.4b-deduped"
  "EleutherAI/pythia-410m-deduped"
  "EleutherAI/pythia-70m-deduped"
)

# -------------------------
# Revisions (run SEQUENTIALLY inside the job)
# -------------------------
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


MODEL_ID="EleutherAI/pythia-6.9b-deduped"

# Helper to make filesystem-safe names
sanitize() { echo "$1" | sed 's/[\/:]/__/g'; }
MODEL_TAG="$(sanitize "$MODEL_ID")"

echo "SLURM job: ${SLURM_JOB_ID:-NA}, array task: ${SLURM_ARRAY_TASK_ID:-NA}"
echo "Selected MODEL_ID: $MODEL_ID"

# -------------------------
# Cache + HF env
# -------------------------
CACHE_DIR="$WORKING_DIR/_exp1_cache"
export HF_HOME="$CACHE_DIR/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$HF_HOME/xdg"
export TOKENIZERS_PARALLELISM="false"
mkdir -p "$TRANSFORMERS_CACHE" "$HUGGINGFACE_HUB_CACHE" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME"

# -------------------------
# Python env
# -------------------------
source "$WORKING_DIR/env/bin/activate"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "Python venv: $VIRTUAL_ENV"
else
  echo "WARNING: Python virtual environment is not activated."
fi

# -------------------------
# Run params
# -------------------------
OUT_DIR="$WORKING_DIR/output/exp_1"
SEQ_LEN="${SEQ_LEN:-2048}"
NUM_BLOCKS="${NUM_BLOCKS:-5000}"
LOSS_BATCH_SIZE="${LOSS_BATCH_SIZE:-1}"
GEOM_BATCH_SIZE="${GEOM_BATCH_SIZE:-1}"
DTYPE="${DTYPE:-bfloat16}"

mkdir -p "$OUT_DIR/per_model/$MODEL_TAG/logs"

# -------------------------
# Sequentially run all revisions for this model
# -------------------------
for REVISION in "${REVISIONS[@]}"; do
  echo "============================================================"
  echo "[$(date)] MODEL=$MODEL_ID  REVISION=$REVISION"
  echo "============================================================"

  LOG_FILE="$OUT_DIR/per_model/$MODEL_TAG/logs/${MODEL_TAG}__${REVISION}.log"

  python -m scripts.exp_1.main run_one \
    --cache_dir "$CACHE_DIR" \
    --out_dir "$OUT_DIR" \
    --model_id "$MODEL_ID" \
    --revision "$REVISION" \
    --seq_len "$SEQ_LEN" \
    --num_blocks "$NUM_BLOCKS" \
    --loss_batch_size "$LOSS_BATCH_SIZE" \
    --geom_batch_size "$GEOM_BATCH_SIZE" \
    --dtype "$DTYPE" \
    2>&1 | tee "$LOG_FILE"

  echo "[$(date)] DONE: MODEL=$MODEL_ID  REVISION=$REVISION"
done

echo "[$(date)] ALL DONE for MODEL=$MODEL_ID"
