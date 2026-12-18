# Reproducing OSFAL

## Reference training setup

- ViT-B/16 (`vit_base_in`), 256 x 128 inputs, ImageNet initialization.
- Four-GPU distributed training, seed 1234, 120 epochs, SGD, learning rate
  0.032. Learning-rate schedule, augmentations and baseline losses are in
  the two configs and inherited from UAD.
- PKM sampling: each GPU selects 16 identities, with four images per
  identity per modality: 64 RGB + 64 NIR + 64 TIR images on each GPU.
  `SOLVER.IMS_PER_BATCH=256` counts global samples **per modality**; the
  actual global image count is 768. Views are not forced to balance.
- OCSFA: RGB reference; two full-rank Cayley spectral maps; modality mean
  EMA momentum 0.99; weight 0.10. Its warmup/ramp are 5/10 epochs.
- LLCVL: weight 0.05, temperature 0.20. The detached epoch statistics,
  3 seeds x 5 identity partitions, voting thresholds, three-epoch stability
  criterion, activation deadline and five-epoch loss ramp are preserved.
- The model still learns its boundary during reproduction. It is not
  replaced by a manually chosen block. The released weights retain the
  boundary selected during their original training.

Training with one GPU is supported by overriding `MODEL.DIST_TRAIN False`,
but it changes the training topology. A smaller local batch is not an
equivalent reproduction of the four-GPU result.

## Evaluation

The final canonicalized feature is taken before the BN neck and L2
normalized. All same-camera gallery images are excluded, regardless of
identity; do not substitute the common same-ID/same-camera-only exclusion.
The standard metric computes a complete ranking, with no top-k truncation
or re-ranking. Queries without an admissible positive are excluded from
that protocol's denominator.

`test.py` loads the full author checkpoint and disables ImageNet loading,
distributed training, and test-time EMA updates. Neither evaluation nor
the released checkpoint requires the separate ImageNet initialization file.
For 2337, full-ranking evaluation can require substantial host memory.
Reduce `TEST.IMS_PER_BATCH` if GPU memory is limited; this changes feature
extraction batch size, not the gallery or ranking protocol.

## Checkpoint compatibility

Four training-only selector buffers were introduced after the 1000 run:

```text
adaptive_view_layer_selector.last_candidate_index
adaptive_view_layer_selector.routing_previous_index
adaptive_view_layer_selector.routing_switch_count
adaptive_view_layer_selector.routing_last_switch_at_epoch
```

The release loader permits only these missing buffers. Missing learned
parameters or inference statistics, unexpected tensors and incompatible
shapes are errors. All existing tensors are loaded; classifier parameters
are not silently discarded.

## Basic ablations

Use a separate output directory for every run. With the 1000 config:

| Setting | Command-line overrides |
|---|---|
| Full OSFAL | none |
| OCSFA only | `MODEL.BACKBONE_VIEW_LOSS_WEIGHT 0.0 MODEL.BACKBONE_VIEW_TRANSITION_BOUNDARY_SELECTION False` |
| LLCVL only | `MODEL.CFOT_ENABLED False MODEL.CFOT_LOSS_WEIGHT 0.0` |
| Baseline | both sets of overrides above |

The OCSFA loss weight alone is not a structure-removal ablation: remove
the feature-path module with `CFOT_ENABLED False` when testing the baseline.

## Check the release locally

These checks do not need the dataset or ImageNet initialization:

```bash
python -m unittest discover -s tests
python tools/check_release.py --dataset 1000
python tools/check_release.py --dataset 2337
```

`--training-smoke` additionally checks finite gradients without taking an
optimizer step. This is an implementation check, not an additional
training run or a replacement for the recorded retrieval experiments.
