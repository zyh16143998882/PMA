# PMA: Towards Parameter-Efficient Point Cloud Understanding via Point Mamba Adapter

This repository provides the official implementation of [**PMA: Towards Parameter-Efficient Point Cloud Understanding via Point Mamba Adapter**](https://openaccess.thecvf.com/content/CVPR2025/papers/Zha_PMA_Towards_Parameter-Efficient_Point_Cloud_Understanding_via_Point_Mamba_Adapter_CVPR_2025_paper.pdf) at CVPR 2025.




## 1. Introduction

Applying pre-trained models to assist point cloud understanding has recently become a mainstream paradigm in 3D perception. However, existing application strategies are straightforward, utilizing only the final output of the pre-trained model for various task heads. It neglects the rich complementary information in the intermediate layer, thereby failing to fully unlock the potential of pre-trained models. To overcome this limitation, we propose an orthogonal solution: Point Mamba Adapter (PMA), which constructs an ordered feature sequence from all layers of the pre-trained model and leverages Mamba to fuse all complementary semantics, thereby promoting comprehensive point cloud understanding. Constructing this ordered sequence is non-trivial due to the inherent isotropy of 3D space. Therefore, we further propose a geometryconstrained gate prompt generator (G2PG) shared across different layers, which applies shared geometric constraints to the output gates of the Mamba and dynamically optimizes the spatial order, thus enabling more effective integration of multi-layer information. Extensive experiments conducted on challenging point cloud datasets across various tasks demonstrate that our PMA elevates the capability for point cloud understanding to a new level by fusing diverse complementary intermediate features

![img.png](figure/framework.png)

In the following, we will guide you how to use this repository step by step. 🤗

## 2. Preparation
```bash
git clone https://github.com/zyh16143998882/PMA.git
cd PMA/
```
### 2.1 Requirements

```bash
conda create -y -n pma python=3.9
conda activate pma
ppip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt

# PointNet++
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"

# GPU kNN
pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl

pip install causal-conv1d==1.1.1
pip install mamba-ssm==1.1.1
```

### 2.2 Download the point cloud datasets and organize them properly
Before running the code, we need to make sure that everything needed is ready. 
First, the working directory is expected to be organized as below:

<details><summary>click to expand 👈</summary>

```
PMA/
├── cfgs/
├── data/
│   ├── ModelNet/ # ModelNet40
│   │   └── modelnet40_normal_resampled/
│   │       ├── modelnet40_shape_names.txt
│   │       ├── modelnet40_train.txt
│   │       ├── modelnet40_test.txt
│   │       ├── modelnet40_train_8192pts_fps.dat
│   │       └── modelnet40_test_8192pts_fps.dat
│   ├── ModelNetFewshot/ # ModelNet Few-shot
│   │   ├── 5way10shot/
│   │   │   ├── 0.pkl
│   │   │   ├── ...
│   │   │   └── 9.pkl
│   │   ├── 5way20shot/
│   │   │   ├── ...
│   │   │   ...
│   │   ├── 10way10shot/
│   │   │   ├── ...
│   │   │   ...
│   │   └── 10way20shot/
│   │       ├── ...
│   │       ...
│   ├── ScanObjectNN/ # ScanObjectNN
│   │   ├── main_split/
│   │   │   ├── training_objectdataset_augmentedrot_scale75.h5
│   │   │   ├── test_objectdataset_augmentedrot_scale75.h5
│   │   │   ├── training_objectdataset.h5
│   │   │   └── test_objectdataset.h5
│   │   └── main_split_nobg/
│   │       ├── training_objectdataset.h5
│   │       └── test_objectdataset.h5
│   ├── ShapeNet55-34/ # ShapeNet55/34
│   │   ├── shapenet_pc/
│   │   │   ├── 02691156-1a04e3eab45ca15dd86060f189eb133.npy
│   │   │   ├── 02691156-1a6ad7a24bb89733f412783097373bdc.npy
│   │   │   ├── ...
│   │   │   ...
│   │   └── ShapeNet-55/
│   │       ├── train.txt
│   │       └── test.txt
│   └── shapenetcore_partanno_segmentation_benchmark_v0_normal/ # ShapeNetPart
│       ├── 02691156/
│       │   ├── 1a04e3eab45ca15dd86060f189eb133.txt
│       │   ├── ...
│       │   ...
│       │── ...
│       │── train_test_split/
│       └── synsetoffset2category.txt
├── datasets/
├── ...
...
```
</details>

Here we have also collected the download links of required datasets for you:
- ShapeNet55/34 (for pre-training): [[link](https://github.com/lulutang0608/Point-BERT/blob/49e2c7407d351ce8fe65764bbddd5d9c0e0a4c52/DATASET.md)].
- ScanObjectNN: [[link](https://hkust-vgd.github.io/scanobjectnn/)].
- ModelNet40: [[link 1](https://github.com/lulutang0608/Point-BERT/blob/49e2c7407d351ce8fe65764bbddd5d9c0e0a4c52/DATASET.md)] (pre-processed) or [[link 2](https://modelnet.cs.princeton.edu/)] (raw).
- ModelNet Few-shot: [[link](https://github.com/lulutang0608/Point-BERT/blob/49e2c7407d351ce8fe65764bbddd5d9c0e0a4c52/DATASET.md)].
- ShapeNetPart: [[link](https://shapenet.cs.stanford.edu/media/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip)].



## 3. Download the pre-train point cloud models

Download the weights of each pre-trained point cloud model from their official repositories and place them in the "ckpts" directory.

[Point-BERT](https://cloud.tsinghua.edu.cn/f/202b29805eea45d7be92/?dl=1), [Point-MAE](https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth), [Point-GPT](https://drive.google.com/file/d/1Kh6f6gFR12Y86FAeBtMU9NbNpB5vZnpu/view?usp=sharing)

The ckpts directory is expected to be organized as below:
```
PMA/
├── cfgs/
├── ckpts/
│   ├── bert.pth
│   ├── mae.pth
│   ├── gptl.pth
...
```


## 4. Tune pre-trained point cloud models on downstream tasks


### 4.1 Object Classification

<details><summary>ModelNet40 (click to expand 👈)</summary>

```
cd sh
bash model_bert_pma.sh  # Point-BERT
bash model_pma.sh       # Point-MAE
bash model_gpt_pma.sh       # Point-GPTL
```
</details>

<details><summary>ScanObjectNN (OBJ-BG) (click to expand 👈)</summary>

```
cd sh
bash bg_bert_pma.sh  # Point-BERT
bash bg_pma.sh       # Point-MAE
bash bg_gpt_pma.sh       # Point-GPTL
```
</details>

<details><summary>ScanObjectNN (OBJ-ONLY) (click to expand 👈)</summary>

```cd sh
bash only_bert_pma.sh  # Point-BERT
bash only_pma.sh       # Point-MAE
bash only_gpt_pma.sh       # Point-GPTL
```
</details>

<details><summary>ScanObjectNN (PB-T50-RS) (click to expand 👈)</summary>

```
bash hard_bert_pma.sh  # Point-BERT
bash hard_pma.sh       # Point-MAE
bash hard_gpt_pma.sh       # Point-GPTL
```
</details>



### 4.2 Part Segmentation on ShapeNet-Part

<details><summary>Part Segmentation (click to expand 👈)</summary>

```python
cd segmentation

CUDA_VISIBLE_DEVICES=0 python main.py --log_dir mae_ma_log --ckpts ../ckpts/mae.pth --seed 0 --model mae_ma --epoch 300
CUDA_VISIBLE_DEVICES=0 python main.py --log_dir bert_ma_log --ckpts ../ckpts/mae.pth --seed 0 --model bert_ma --epoch 300
CUDA_VISIBLE_DEVICES=0 python main.py --log_dir gpt_ma_log --ckpts ../ckpts/mae.pth --seed 0 --model gpt_ma --epoch 300
```
</details>


## 5. Validate with checkpoints
For reproducibility, logs and checkpoints of fine-tuned models of Point-GPT and Point-MAE can be found in the table below.

***Notes***: As the server hosting the original artifacts was wiped, the code and checkpoints herein represent a reproduction. Most experimental results match or outperform the original paper, with a few metrics showing a slight degradation..

| Model        | Dataset           | Tuned Parameters     | Acc.       | Checkpoints Download                                                                                     |
|--------------|-------------------|----------------------|------------|----------------------------------------------------------------------------------------------------------|
| Point-MAE    | ScanObjectNN      | 1.1M                 | 90.71%     | [OBJ-BG](https://cloud.tsinghua.edu.cn/f/3117fe73ad1a4bbe89f5/?dl=1)          |
| Point-MAE    | ScanObjectNN      | 1.1M                 | 90.88%     | [OBJ-ONLY](https://cloud.tsinghua.edu.cn/f/a996f3ba9a5847f19035/?dl=1)          |
| Point-MAE    | ScanObjectNN      | 1.1M                 | 86.44%     | [PB-T50-RS](https://cloud.tsinghua.edu.cn/f/01a529f2241e4570a28c/?dl=1)          |
| Point-MAE    | ScanObjectNN      | 1.1M                 | 94.04%     | [ModelNet](https://cloud.tsinghua.edu.cn/f/ee0210cd1bf1456fbee4/?dl=1)          |
| Point-GPT    | ScanObjectNN      | 4.9M                 | 98.97%     | [OBJ-BG](https://cloud.tsinghua.edu.cn/f/ee9a827024524b209a44/?dl=1)          |
| Point-GPT    | ScanObjectNN      | 4.9M                 | 96.90%     | [OBJ-ONLY](https://cloud.tsinghua.edu.cn/f/ac2cedb0f657424fa083/?dl=1)          |
| Point-GPT    | ScanObjectNN      | 4.9M                 | 95.52%     | [PB-T50-RS](https://cloud.tsinghua.edu.cn/f/8b9b89ec654342c7b141/?dl=1)          |
| Point-GPT    | ScanObjectNN      | 4.9M                 | 94.85%     | [ModelNet](https://cloud.tsinghua.edu.cn/f/a0acae4abb624e3eaa0c/?dl=1)          |







The evaluation commands with checkpoints should be in the following format:
```python
CUDA_VISIBLE_DEVICES=<GPU> python main.py --test --config <yaml_file_name> --exp_name <output_file_name> --ckpts <path/to/ckpt>
```

<details><summary>For Point-MAE model, click to expand 👈</summary>

```python
# object classification on ScanObjectNN (PB-T50-RS)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_hardest_ma.yaml --ckpts ./checkpoint/mae/hard/ckpt-best.pth --test --exp_name hard_mae_test

# object classification on ScanObjectNN (OBJ-BG)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_objbg_ma.yaml --ckpts ./checkpoint/mae/bg/ckpt-best.pth --test --exp_name bg_mae_test

# object classification on ScanObjectNN (OBJ-ONLY)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_objonly_ma.yaml --ckpts ./checkpoint/mae/only/ckpt-best.pth --test --exp_name only_mae_test

# object classification on ModelNet40
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_modelnet_ma.yaml --ckpts ./checkpoint/mae/model/ckpt-best.pth --test --exp_name model_mae_test
```
</details>

<details><summary>For PointGPT model, click to expand 👈</summary>

```python
# object classification on ScanObjectNN (PB-T50-RS)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_hardest_gpt_ma.yaml --ckpts ./checkpoint/gpt/hard/ckpt-best.pth --test --exp_name hard_gpt_test

# object classification on ScanObjectNN (OBJ-BG)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_objbg_gpt_ma.yaml --ckpts ./checkpoint/gpt/bg/ckpt-best.pth --test --exp_name bg_gpt_test

# object classification on ScanObjectNN (OBJ-ONLY)
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_scan_objonly_gpt_ma.yaml --ckpts ./checkpoint/gpt/only/ckpt-best.pth --test --exp_name only_gpt_test

# object classification on ModelNet40
CUDA_VISIBLE_DEVICES=0 python main.py --config cfgs/finetune_modelnet_gpt_ma.yaml --ckpts ./checkpoint/gpt/model/ckpt-best.pth --test --exp_name model_gpt_test
```
</details>



## 6. Bibliography

If you find this code useful or use the toolkit in your work, please consider citing:

```
@inproceedings{zha2025pma,
  title={PMA: Towards Parameter-Efficient Point Cloud Understanding via Point Mamba Adapter},
  author={Zha, Yaohua and Wang, Yanzi and Guo, Hang and Wang, Jinpeng and Dai, Tao and Chen, Bin and Ouyang, Zhihao and Yuerong, Xue and Chen, Ke and Xia, Shu-Tao},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={16976--16986},
  year={2025}
}
```

## 7. Acknowledgements

Our codes are built upon [Point-BERT](https://github.com/Julie-tang00/Point-BERT), [Point-MAE](https://github.com/Pang-Yatian/Point-MAE), [Point-GPT](https://github.com/CGuangyan-BIT/PointGPT), [Mamba](https://github.com/state-spaces/mamba)). Thanks for their efforts.

## 8. Contact
If you have any question, you can raise an issue or email Yaohua Zha (zyh1614399882@gmail.com).