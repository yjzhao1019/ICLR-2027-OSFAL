# Paper checkpoints

Download the two original author weights from
[Google Drive](https://drive.google.com/drive/folders/1X7bQMqQuXFoDcOQKJKRr5ZJXS9EhQsOI?usp=sharing).
They are model state dictionaries, not resumable optimizer checkpoints. Both include the
encoder, OCSFA matrices, modality EMA means, BN state and LLCVL selector state.

| Dataset | mAP | Rank-1 | Rank-5 | Rank-10 |
|---|---:|---:|---:|---:|
| WHU-MARS-1000 | 12.3 | 34.3 | 51.4 | 58.8 |
| WHU-MARS-2337 | 10.4 | 28.8 | 43.5 | 50.8 |

Metrics are percentages. Full-precision author records, byte sizes and
checksums are in `manifest.json`. These results use the original feature
retrieval protocol without gallery centering, diffusion, or re-ranking.

Place both downloaded files in `checkpoints/`:

```text
checkpoints/
  osfal_whumars1000.pth
  osfal_whumars2337.pth
```

The model files are ignored by Git. Check the hashes and model loading with:

```bash
python tools/check_release.py --dataset 1000
python tools/check_release.py --dataset 2337
```
