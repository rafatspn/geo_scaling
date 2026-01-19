#!/usr/bin/env bash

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

HF_DATASET="${HF_DATASET:-allenai/c4}"
HF_SPLIT="${HF_SPLIT:-validation}"
HF_TEXT_FIELD="${HF_TEXT_FIELD:-text}"

SEQ_LEN="${SEQ_LEN:-2048}"
NUM_TEXT_DOCS="${NUM_TEXT_DOCS:-20000}"

mkdir -p "$OUT_DIR"



