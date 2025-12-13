#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_modelnet_gpt_ma.yaml --test --vote --exp_name vote_model_pma_gpt --ckpts ./checkpoint/gpt/model/ckpt-best.pth