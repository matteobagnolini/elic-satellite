#!/bin/bash

# Define the lambda values you want to iterate over
LAMBDA_VALUES=("4e-4" "16e-4" "32e-4" "64e-4" "150e-4" "300e-4" "483e-4")

# Set shared parameters
GPU_ID=0
DATASET="lr"

echo "Starting Grid Search for Lambda values..."

for val in "${LAMBDA_VALUES[@]}"; do
    # Create a dynamic experiment name based on the lambda value
    CURRENT_EXP="train_${DATASET}_lambda_${val}"
    
    echo "--------------------------------------------------------"
    echo "Launching: $CURRENT_EXP with lambda=$val"
    
    # Run the base script. We redirect the output here instead.
    bash run_training.sh -e "$CURRENT_EXP" -g "$GPU_ID" -w "$DATASET" -l "$val" > "${CURRENT_EXP}.out" 2>&1
    
    echo "Finished: $CURRENT_EXP"
done

echo "All training runs completed successfully!"