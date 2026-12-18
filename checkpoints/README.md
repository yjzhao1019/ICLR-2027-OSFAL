# Paper checkpoints

Download the two original author weights from
[Google Drive](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing).
They are model state dictionaries, not resumable optimizer checkpoints. Both include the
encoder, OCSFA matrices, modality EMA means, BN state and LLCVL selector state.

| Dataset | Epoch | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|---:|
| WHU-MARS-1000 | 114 | 12.3 | 34.3 | 51.4 | 58.8 |
| WHU-MARS-2337 | 117 | 10.4 | 28.8 | 43.5 | 50.8 |

Metrics are percentages. Full-precision author records, byte sizes and
checksums are in `manifest.json`. These results use the original feature
retrieval protocol without gallery centering, diffusion, or re-ranking.

The 2337 file is the best Rank-1 checkpoint **within the original 120-epoch
training**, not the extended-training epoch-129 checkpoint. The 1000 best
mAP checkpoint is epoch 113; the released epoch-114 file is the paper's
Rank-1 checkpoint. Do not combine metrics from independent checkpoints.

The Google Drive filenames omit the epoch. After placing both downloads
in `checkpoints/`, rename them to match the configs and manifest:

| Google Drive filename | Filename used by the code |
|---|---|
| `osfal_whumars1000.pth` | `osfal_whumars1000_epoch114.pth` |
| `osfal_whumars2337.pth` | `osfal_whumars2337_epoch117.pth` |

From the repository root:

```bash
mv checkpoints/osfal_whumars1000.pth checkpoints/osfal_whumars1000_epoch114.pth
mv checkpoints/osfal_whumars2337.pth checkpoints/osfal_whumars2337_epoch117.pth
```

The resulting layout is:

```text
checkpoints/
  osfal_whumars1000_epoch114.pth
  osfal_whumars2337_epoch117.pth
```

The model files are ignored by Git. Check the hashes and model loading with:

```bash
python tools/check_release.py --dataset 1000
python tools/check_release.py --dataset 2337
```
