#!/bin/bash

# 1. Set default values (in case you don't pass them)
EXP_NAME="test"
GPU_ID=0
WORLDSTRAT_DATASET=lr
CHECKPOINT="" # Added default for checkpoint

LR_DATASET_DIR=/media/SSD2/bagnolini/worldstrat/lr_dataset_l1c
HR_DATASET_DIR=/media/SSD2/bagnolini/worldstrat/hr_dataset

# 2. Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -e|--exp) EXP_NAME="$2"; shift ;;
        -g|--gpu-id) GPU_ID="$2"; shift ;;
        -w|--worldstrat) WORLDSTRAT_DATASET="$2"; shift;;
        -c|--checkpoint) CHECKPOINT="$2"; shift;;
        -h|--help) 
            echo "Usage: bash test.sh [-e|--exp EXPERIMENT_NAME] [-g|--gpu-id GPU_ID] [-w|--worldstrat lr|hr] [-c|--checkpoint PATH]"
            exit 0 
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [ "$WORLDSTRAT_DATASET" == "lr" ]; then
    DATASET_DIR=$LR_DATASET_DIR
elif [ "$WORLDSTRAT_DATASET" == "hr" ]; then
    DATASET_DIR=$HR_DATASET_DIR
else
    echo "Error: Invalid argument for worldstrat dataset. Please specify 'lr' or 'hr'."
    exit 1
fi

if [ -z "$CHECKPOINT" ]; then
    echo "Warning: No checkpoint provided. Ensure your test.py handles a null checkpoint if expected."
fi

echo "Starting testing... Experiment: $EXP_NAME | GPU: $GPU_ID | Dataset: $WORLDSTRAT_DATASET"
echo "Using dataset path: $DATASET_DIR"
if [ -n "$CHECKPOINT" ]; then
    echo "Using checkpoint: $CHECKPOINT"
fi
echo "Logs will be written to: ${EXP_NAME}_test.out"

# 3. Setup paths
work_path=$(dirname $0)
export PYTHONPATH=..:$PYTHONPATH

# 4. Run the python script with the dynamic variables
CUDA_VISIBLE_DEVICES=$GPU_ID nohup python test.py \
    -exp "$EXP_NAME" \
    -d "${DATASET_DIR}" \
    --worldstrat "${WORLDSTRAT_DATASET}" \
    --checkpoint "${CHECKPOINT}" \
    --test-batch-size 1 > "${EXP_NAME}_test.out" 2>&1 &