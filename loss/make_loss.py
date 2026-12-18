# encoding: utf-8

import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .wrt_loss import TripletLoss_WRT
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss
from .gaussian_align_loss import batch_gaussian_align_loss


def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        triplet = TripletLoss()
        print("using soft triplet loss for training")
    elif 'wrt' in cfg.MODEL.METRIC_LOSS_TYPE:
        triplet = TripletLoss_WRT()
        print("using WRT loss for training")
    else:
        raise ValueError('expected METRIC_LOSS_TYPE should be triplet or wrt but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)

    if sampler.upper() != 'PKM':
        raise ValueError('expected PKM sampler, but got {}'.format(sampler))

    def loss_func(score, feat, target, group_ids=None, gauss_weight=1.0, fcrl_loss=None):
        if cfg.MODEL.IF_LABELSMOOTH == 'on':
            ID_LOSS = xent(score, target)
        else:
            ID_LOSS = F.cross_entropy(score, target)

        TRI_LOSS = triplet(feat, target)[0]
        gauss_align_loss = feat.new_tensor(0.0)
        if cfg.MODEL.GAUSS_ALIGN_LOSS_WEIGHT > 0 and group_ids is not None:
            gauss_align_loss = batch_gaussian_align_loss(
                feat,
                target,
                group_ids,
                mean_weight=cfg.MODEL.GAUSS_ALIGN_MEAN_WEIGHT,
                var_weight=cfg.MODEL.GAUSS_ALIGN_VAR_WEIGHT,
                mean_metric=cfg.MODEL.GAUSS_ALIGN_MEAN_METRIC,
                dim_norm=cfg.MODEL.GAUSS_ALIGN_DIM_NORM,
                min_samples_per_group=cfg.MODEL.GAUSS_ALIGN_MIN_SAMPLES_PER_GROUP,
            )

        total_loss = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
        total_loss = total_loss + cfg.MODEL.GAUSS_ALIGN_LOSS_WEIGHT * gauss_weight * gauss_align_loss
        if fcrl_loss is not None:
            total_loss = total_loss + cfg.MODEL.FCRL_LOSS_WEIGHT * fcrl_loss
        return total_loss, ID_LOSS, TRI_LOSS, gauss_align_loss

    return loss_func, center_criterion
