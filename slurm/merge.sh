#!/usr/bin/env bash

set -euo pipefail

WORKING_DIR=/lustre/hdd/LAS/jannesar-lab/araf/geo_scaling

cd $WORKING_DIR

echo "Working directory: $WORKING_DIR"

source "$WORKING_DIR/env/bin/activate"

if [[ -n "$VIRTUAL_ENV" ]]; then
    echo "Python virtual environment is activated at: $VIRTUAL_ENV"
else
    echo "Python virtual environment is not activated."
fi

OUT_DIR="$WORKING_DIR/output/exp_1"


mkdir -p "$OUT_DIR"

python -m scripts.exp_1.main merge_rows \
  --out_dir "$OUT_DIR" 



