#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=1 python main.py --config cfgs/finetune_scan_objonly_ma.yaml --finetune_model --seed ${seed} --exp_name only_pma_${seed} --ckpts ckpts/mae.pth
done