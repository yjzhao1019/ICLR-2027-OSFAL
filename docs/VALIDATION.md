# Release validation

Both original paper weights were checked after preparing this release:

- WHU-MARS-1000 epoch 114 and WHU-MARS-2337 epoch 117 load with all learned
  parameters and inference statistics present.
- Both produce finite 768-dimensional features for RGB/NIR/TIR under
  Ground and Aerial camera labels, without changing inference buffers.
- On the same seeded inputs, the release and archived reference runtime
  produce exactly equal features (maximum absolute difference 0.0).
- A backward-only training check on the 1000 model produces finite
  gradients. No optimizer step is taken and no checkpoint is resaved.
- The targeted unit checks cover nontrivial Cayley orthogonality, inverse,
  distance preservation and gradient flow; the exact within-modality
  bidirectional LLCVL objective; and exclusion of different-ID candidates
  from the query camera.

Machine-readable checkpoint reports:
[1000](validation1000.json), [2337](validation2337.json).

The local compatibility checks used Python 3.10.13, PyTorch 2.3.1+cu121,
torchvision 0.18.1+cu121 and timm 1.0.15. The reference training environment
is PyTorch 2.2.2 / torchvision 0.17.2; CI additionally checks its CPU build.
This release validation does not constitute a new 120-epoch training run
or a new dataset evaluation. Reported retrieval metrics are the original
author records linked to the unchanged checkpoint hashes.
