#!/bin/bash

for seed in 13 16 21684 42 763
do
    echo "Running THINGS-EEG seed ${seed}"
    python main_clip.py \
        --config configs/OVAL_EEG.yaml \
        --brain_data EEG \
        --vision_backbone RN101 \
        --brain_backbone TSconvL \
        --epoch 50 \
        --lr 3e-4 \
        --gpu 0 \
        --seed "${seed}"
done
