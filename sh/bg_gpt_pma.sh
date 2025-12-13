#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=1 python main.py --config cfgs/finetune_scan_objbg_gpt_ma.yaml --finetune_model --seed ${seed} --exp_name bg_pma_gptl_${seed} --ckpts ckpts/gptl.pth
done