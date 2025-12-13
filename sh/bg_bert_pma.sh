#!/bin/bash


cd ..
for seed in $(seq 0 7)
do
  CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_objbg_ma_bert.yaml --finetune_model --seed ${seed} --exp_name bg_pma_bert_${seed} --ckpts ckpts/bert.pth
done