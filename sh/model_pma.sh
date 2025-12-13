#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=6 python main.py --config cfgs/finetune_modelnet_ma.yaml --finetune_model --seed ${seed} --exp_name model_pma_${seed} --ckpts ckpts/mae.pth
done