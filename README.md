# OSFAL — ICLR 2027

Official implementation of **OSFAL: Orthogonal Cross-Spectral Feature
Alignment and Layer-Localized Cross-View Learning for Any-Scenario Person
Re-Identification**.

[Paper and discussion](https://openreview.net/forum?id=3WJt45k8b3) |
[Google Drive weights](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing) |
[Checkpoints](checkpoints/README.md) |
[Reproduction details](docs/REPRODUCIBILITY.md)

![OSFAL overview](assets/overview.png)

OSFAL addresses spectral and view variations through two components:

- **OCSFA** mean-centers each modality, maps features with a learnable
  orthogonal transformation, and translates them to a shared reference
  center. Identity-wise condition-prototype consistency guides alignment.
- **LLCVL** locates an encoder block boundary from detached statistics and
  applies bidirectional Ground/Aerial contrastive supervision within each
  modality. It introduces no additional inference branch.

## Results and pretrained models

| Dataset | mAP | Rank-1 | Rank-5 | Rank-10 | Model |
|---|---:|---:|---:|---:|---|
| WHU-MARS-1000 | 12.3 | 34.3 | 51.4 | 58.8 | [Epoch 114](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing) |
| WHU-MARS-2337 | 10.4 | 28.8 | 43.5 | 50.8 | [Epoch 117](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing) |

All metrics are percentages under the standard full-scenario protocol.
The weights are the original author checkpoints. See the
[manifest](checkpoints/manifest.json) for full-precision results and hashes.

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
Place the downloaded files in
`checkpoints/` and follow the filename mapping in its
[README](checkpoints/README.md); the Google Drive filenames omit the epoch.
The GitHub repository contains code and checkpoint metadata, not model weights.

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

On disk, `IR` denotes NIR and `Thermal` denotes TIR. Use the original
train/query/test splits. Set `DATASETS.ROOT_DIR` to the directory containing
these dataset folders. Dataset images are not included in this repository.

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

For a GPU with less memory, append `TEST.IMS_PER_BATCH 256`. Retrieval uses
normalized final features, excludes all same-camera candidates, and does
not use re-ranking or test-time mean updates.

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

Both configs train for 120 epochs with seed 1234. `IMS_PER_BATCH=256`
counts global images per modality; there are 768 images across all three
modalities. Evaluation is every 10 epochs through epoch 80 and every epoch
afterward. The code saves the rolling training state and independent best
Rank-1 and best-mAP models. Use a fresh output directory for a new run.

See [reproduction details](docs/REPRODUCIBILITY.md) for sampling, the loss
schedule, checkpoint compatibility, resume settings and ablation overrides.

## Code map

| Component | Implementation |
|---|---|
| OCSFA spectral canonicalization | `model/cfot.py` |
| LLCVL block localization | `loss/adaptive_view_layer_selector.py` |
| LLCVL cross-view loss | `loss/cross_view_prototype_loss.py` |
| Shared encoder and integration | `model/make_model.py` |
| Training and evaluation | `processor/processor.py` |
| Modality-balanced PKM sampler | `datasets/sampler_ddp.py` |

The internal names `CFOT` and `BACKBONE_VIEW` are retained for compatibility
with the original checkpoints. The supplied configs enable the OSFAL
components described above.

## Acknowledgements and citation

Our implementation builds on [WHU-MARS/UAD](https://github.com/msm8976/WHU-MARS)
and [TransReID](https://github.com/damo-cv/TransReID). Please cite OSFAL and
the WHU-MARS benchmark when using this work. The paper's current metadata
and citation export are available on [OpenReview](https://openreview.net/forum?id=3WJt45k8b3).

See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and the
applicable upstream licensing information.

Original OSFAL contributions are MIT-licensed; the license does not
relicense upstream code or dataset images. See [LICENSE](LICENSE).
Release checks are summarized in [validation notes](docs/VALIDATION.md).
