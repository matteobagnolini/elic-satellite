#!/bin/bash

# 1. Set default values (in case you don't pass them)
EXP_NAME="train"
GPU_ID=0

# 2. Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -e|--exp) EXP_NAME="$2"; shift ;;
        -g|--gpu-id) GPU_ID="$2"; shift ;;
        -h|--help) 
            echo "Usage: bash train.sh [-e|--exp EXPERIMENT_NAME] [-g|--gpu_id GPU_ID]"
            exit 0 
            ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

echo "Starting training... Experiment: $EXP_NAME | GPU: $GPU_ID"
echo "Logs will be written to: ${EXP_NAME}.out"

# 3. Setup paths
work_path=$(dirname $0)
export PYTHONPATH=..:$PYTHONPATH

# 4. Run the python script with the dynamic variables
CUDA_VISIBLE_DEVICES=$GPU_ID nohup python train.py \
    -exp "$EXP_NAME" \
    -d /media/SSD2/bagnolini/worldstrat/lr_dataset_l1c \
    --epochs 1000 \
    -lr 1e-4 \
    --lambda 0.05 \
    --patch-size 256 256 \
    --batch-size 56 \
    --test-batch-size 48 > "${EXP_NAME}.out" 2>&1 &