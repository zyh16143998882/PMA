#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=2 python main.py --config cfgs/finetune_scan_objonly_gpt_ma.yaml --finetune_model --seed ${seed} --exp_name only_pma_gptl_${seed} --ckpts ckpts/gptl.pth
done