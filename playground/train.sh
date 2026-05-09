#!/bin/bash

# 1. Set default values (in case you don't pass them)
EXP_NAME="train"
GPU_ID=0
WORLDSTRAT_DATASET=lr

LR_DATASET_DIR=/media/SSD2/bagnolini/worldstrat/lr_dataset_l1c
HR_DATASET_DIR=/media/SSD2/bagnolini/worldstrat/hr_dataset

LAMBDA="4e-4"


# 2. Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -e|--exp) EXP_NAME="$2"; shift ;;
        -g|--gpu-id) GPU_ID="$2"; shift ;;
        -w|--worldstrat) WORLDSTRAT_DATASET="$2"; shift;;
        -l|--lambda) LAMBDA="$2"; shift;;
        -h|--help) 
            echo "Usage: bash train.sh [-e|--exp EXPERIMENT_NAME] [-g|--gpu_id GPU_ID] [-w|--worldstrat lr|hr] [-l|--lambda LAMBDA]"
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

echo "Starting training... Experiment: $EXP_NAME | GPU: $GPU_ID | Dataset: $WORLDSTRAT_DATASET | lambda: $LAMBDA"
echo "Using dataset path: $DATASET_DIR"
echo "Logs will be written to: ${EXP_NAME}.out"

# 3. Setup paths
work_path=$(dirname $0)
export PYTHONPATH=..:$PYTHONPATH

# 4. Run the python script with the dynamic variables
CUDA_VISIBLE_DEVICES=$GPU_ID nohup python train.py \
    -exp "$EXP_NAME" \
    -d "${DATASET_DIR}" \
    --worldstrat "${WORLDSTRAT_DATASET}" \
    --epochs 6000 \
    -lr 1e-4 \
    --lambda "$LAMBDA" \
    --patch-size 256 256 \
    --batch-size 56 \
    --test-batch-size 48 > "${EXP_NAME}.out" 2>&1 &
