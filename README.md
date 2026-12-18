# OSFAL——【ICLR 2027】

Official implementation of **OSFAL: Orthogonal Cross-Spectral Feature
Alignment and Layer-Localized Cross-View Learning for Any-Scenario Person
Re-Identification**.


![OSFAL overview](assets/overview.png)

OSFAL addresses spectral and view variations through two components:

- **OCSFA** mean-centers each modality, maps features with a learnable
  orthogonal transformation, and translates them to a shared reference
  center. Identity-wise condition-prototype consistency guides alignment.
- **LLCVL** locates an encoder block boundary from detached statistics and
  applies bidirectional Ground/Aerial contrastive supervision within each
  modality. It introduces no additional inference branch.

## Results

| Dataset | mAP | Rank-1 | Rank-5 | Rank-10
|---|---:|---:|---:|---:
| WHU-MARS-1000 | 12.3 | 34.3 | 51.4 | 58.8
| WHU-MARS-2337 | 10.4 | 28.8 | 43.5 | 50.8


## Installation

The reference environment is Python 3.10, PyTorch 2.2.2 and torchvision
0.17.2 with CUDA 12.1. Training uses Linux and NCCL.

```bash
git clone https://github.com/yjzhao1019/ICLR-2027-OSFAL.git
cd ICLR-2027-OSFAL
conda create -n osfal python=3.10 -y
conda activate osfal
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Download both model weights from
[Google Drive](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing).
Before evaluation, place them at the following paths relative to the repository root:

```text
checkpoints/osfal_whumars1000.pth
checkpoints/osfal_whumars2337.pth
```


## Dataset

Request [WHU-MARS](https://github.com/msm8976/WHU-MARS#whu-mars-dataset)
from the dataset authors and arrange it as follows:

```text
data/
├── WHU-MARS/
│   ├── train/{RGB,IR,Thermal}/
│   ├── query/{RGB,IR,Thermal}/
│   └── test/{RGB,IR,Thermal}/
└── WHU-MARS-2337/
    ├── train/{RGB,IR,Thermal}/
    ├── query/{RGB,IR,Thermal}/
    └── test/{RGB,IR,Thermal}/
```


## Evaluation

Run from the repository root; only the released model weight is needed:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --config_file configs/osfal_whumars1000.yml \
  DATASETS.ROOT_DIR /path/to/data

CUDA_VISIBLE_DEVICES=0 python test.py \
  --config_file configs/osfal_whumars2337.yml \
  DATASETS.ROOT_DIR /path/to/data
```

## Training

Download the [ViT-B/16 ImageNet initialization](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth)
and place it at `pretrained/jx_vit_base_p16_224-80ecf9dd.pth`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=16666 \
  train.py --config_file configs/osfal_whumars1000.yml \
  DATASETS.ROOT_DIR /path/to/data OUTPUT_DIR outputs/whumars1000

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=16667 \
  train.py --config_file configs/osfal_whumars2337.yml \
  DATASETS.ROOT_DIR /path/to/data OUTPUT_DIR outputs/whumars2337
```

## Acknowledgements and citation

Our implementation builds on [WHU-MARS/UAD](https://github.com/msm8976/WHU-MARS)
and [TransReID](https://github.com/damo-cv/TransReID).

If you find our work useful, please cite OSFAL in your work as follows:

```bibtex
@inproceedings{osfal2027,
  title     = {OSFAL: Orthogonal Cross-Spectral Feature Alignment and Layer-Localized Cross-View Learning for Any-Scenario Person Re-Identification},
  author    = {Yujian Zhao and Haoxuan Xu and Hankun Liu and Bo Li and Guanglin Niu},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

Original OSFAL contributions are released under the
[MIT License](https://opensource.org/license/mit).
Third-party code retains its original copyright notices and license terms.
