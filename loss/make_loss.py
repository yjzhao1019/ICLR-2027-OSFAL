"""Identity classification and weighted regularized triplet baseline losses."""

import torch.nn.functional as F
from .wrt_loss import TripletLoss_WRT
from .center_loss import CenterLoss


def make_loss(cfg, num_classes):
    if cfg.DATALOADER.SAMPLER.upper() != "PKM":
        raise ValueError("OSFAL training requires the modality-balanced PKM sampler")
    triplet = TripletLoss_WRT()
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=2048, use_gpu=True)

    def loss_func(score, features, targets):
        identity = F.cross_entropy(score, targets)
        ranking = triplet(features, targets)[0]
        loss = (
            cfg.MODEL.ID_LOSS_WEIGHT * identity
            + cfg.MODEL.TRIPLET_LOSS_WEIGHT * ranking
        )
        return loss, identity, ranking

    return loss_func, center_criterion
