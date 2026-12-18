# Third-party acknowledgements

## WHU-MARS / UAD

The dataset loader, PKM sampler, baseline training objectives, optimizer,
evaluation utilities and transformer integration build on
[WHU-MARS / UAD](https://github.com/msm8976/WHU-MARS/tree/main/CVPR26_UAD).
Please cite the WHU-MARS paper alongside OSFAL when using this code.

The upstream repository did not provide a standalone code license at the
time this release was prepared. We do not assign a different license to
its code. Please consult the upstream authors for its applicable terms.

WHU-MARS images are distributed by the dataset authors under their dataset
agreement. Obtain the data directly from the upstream project; this
repository does not redistribute the dataset.

## TransReID

The backbone and baseline infrastructure derive from
[TransReID](https://github.com/damo-cv/TransReID), released under the MIT
license. Its license is reproduced in `third_party/TransReID_LICENSE`.

## Other dependencies

PyTorch, torchvision, timm, NumPy, Pillow, PyYAML, tqdm and yacs are separate
dependencies and retain their respective licenses. ImageNet initialization
is obtained from the original timm release and is not included here.

## Release scope

This is the reference runtime used by the released OSFAL checkpoints,
with portable paths and a checked checkpoint loader. Historical internal
names `CFOT` and `BACKBONE_VIEW` are retained to preserve checkpoint
compatibility: the enabled spectral CFOT path implements OCSFA, and the
transition-boundary backbone-view path implements LLCVL. The supplied
configs select the paper's method. Auxiliary compatibility code in the
runtime is disabled by these configs and is not part of the paper's method.
