#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=2 python main.py --config cfgs/finetune_scan_hardest_ma_bert.yaml --finetune_model --seed ${seed} --exp_name hard_pma_bert_${seed} --ckpts ckpts/bert.pth
done