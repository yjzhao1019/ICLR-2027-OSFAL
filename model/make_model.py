import torch
import torch.nn as nn
from .backbones.vit_pytorch import vit_base_in
from .cfot import CFOTModule
from loss.cross_view_prototype_loss import CrossViewPrototypeLoss
from loss.adaptive_view_layer_selector import SemanticTransitionBoundarySelector


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        nn.init.constant_(m.bias, 0.0)
    elif classname.find("Conv") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super().__init__()
        self.in_planes = 768
        self.num_classes = num_classes
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.use_cfot = cfg.MODEL.CFOT_ENABLED and cfg.MODEL.CFOT_LOSS_WEIGHT > 0
        self.use_backbone_view_loss = cfg.MODEL.BACKBONE_VIEW_LOSS_WEIGHT > 0
        self.base = vit_base_in(
            img_size=cfg.INPUT.SIZE_TRAIN,
            sie_xishu=cfg.MODEL.SIE_COE,
            camera=camera_num if cfg.MODEL.SIE_CAMERA else 0,
            view=view_num if cfg.MODEL.SIE_VIEW else 0,
            stride_size=cfg.MODEL.STRIDE_SIZE,
            drop_path_rate=cfg.MODEL.DROP_PATH,
            drop_rate=cfg.MODEL.DROP_OUT,
            attn_drop_rate=cfg.MODEL.ATT_DROP_RATE,
        )
        if cfg.MODEL.PRETRAIN_CHOICE == "imagenet":
            self.base.load_param(cfg.MODEL.PRETRAIN_PATH)
        self.classifier = nn.Linear(self.in_planes, num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        if self.use_cfot:
            self.cfot = CFOTModule(
                self.in_planes,
                num_classes,
                center_align_ref_spectral_id=cfg.MODEL.CFOT_CENTER_ALIGN_REF_SPECTRAL_ID,
                center_align_momentum=cfg.MODEL.CFOT_CENTER_ALIGN_MOMENTUM,
                consistency_weight=cfg.MODEL.CFOT_CONSISTENCY_WEIGHT,
            )
        if self.use_backbone_view_loss:
            self.backbone_view_loss_layers = tuple(range(1, len(self.base.blocks) + 1))
            self.backbone_view_loss = CrossViewPrototypeLoss(
                cfg.MODEL.BACKBONE_VIEW_LOSS_TEMPERATURE
            )
            self.adaptive_view_layer_selector = SemanticTransitionBoundarySelector(
                num_layers=len(self.base.blocks),
                feature_dim=self.in_planes,
                num_classes=num_classes,
                num_modalities=3,
                folds=cfg.MODEL.BACKBONE_VIEW_TRANSITION_FOLDS,
                partition_seeds=cfg.MODEL.BACKBONE_VIEW_TRANSITION_PARTITION_SEEDS,
                min_score_epoch=cfg.MODEL.BACKBONE_VIEW_TRANSITION_MIN_SCORE_EPOCH,
                stability_epochs=cfg.MODEL.BACKBONE_VIEW_TRANSITION_STABILITY_EPOCHS,
                deadline_epoch=cfg.MODEL.BACKBONE_VIEW_TRANSITION_DEADLINE_EPOCH,
                macro_vote_fraction=cfg.MODEL.BACKBONE_VIEW_TRANSITION_MACRO_VOTE_FRACTION,
                modality_vote_fraction=cfg.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_VOTE_FRACTION,
                modality_total_vote_fraction=cfg.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_TOTAL_FRACTION,
            )
        self.last_cfot_loss = self.last_backbone_view_loss = None
        self.last_cfot_stats = self.last_backbone_view_stats = {}

    def forward(self, x, label=None, camids=None, mode=0):
        self.last_cfot_loss = self.last_backbone_view_loss = None
        if mode == 0:
            num_modalities = len(x)
            x = torch.cat(list(x), dim=0)
            labels = label.repeat(num_modalities)
            spectral_ids = torch.cat(
                [torch.full_like(label, m) for m in range(num_modalities)]
            )
            camera_ids = torch.cat(camids, dim=0)
            view_ids = camera_ids.ge(5).long()
            if self.training and self.use_backbone_view_loss:
                global_feat, intermediate = self.base.forward_with_intermediate_clses(
                    x, self.backbone_view_loss_layers, camera_ids
                )
                selector = self.adaptive_view_layer_selector
                selector.update(intermediate, labels, spectral_ids, view_ids)
                self.last_backbone_view_stats = selector.stats()
                if self.last_backbone_view_stats["selector_weights_frozen"]:
                    position = int(selector.selected_index.item())
                    self.last_backbone_view_loss = self.backbone_view_loss(
                        intermediate[position], labels, spectral_ids, view_ids
                    )
                    self.last_backbone_view_stats.update(
                        self.backbone_view_loss.last_stats
                    )
                else:
                    self.last_backbone_view_loss = intermediate[0].sum() * 0.0
            else:
                global_feat = self.base(x, camera_ids, None, view_ids)
            if self.training and self.use_cfot:
                global_feat, self.last_cfot_loss = self.cfot(
                    global_feat, labels, spectral_ids, view_ids
                )
                self.last_cfot_stats = self.cfot.last_stats
            feat = self.bottleneck(global_feat)
            return (
                self.classifier(feat),
                global_feat,
                feat,
                self.last_cfot_loss,
                self.last_backbone_view_loss,
            )
        global_feat = self.base(x)
        if self.use_cfot:
            if camids is None:
                raise ValueError("OCSFA evaluation requires camera IDs")
            spectral_ids = torch.full(
                (x.size(0),), mode - 1, dtype=torch.long, device=x.device
            )
            global_feat = self.cfot.to_retrieval_space(global_feat, spectral_ids)
        feat = self.bottleneck(global_feat)
        return feat if self.neck_feat == "after" else global_feat

    def start_backbone_view_epoch(self, epoch):
        if self.use_backbone_view_loss:
            self.adaptive_view_layer_selector.start_epoch(epoch)

    def finish_backbone_view_epoch(self, epoch):
        if self.use_backbone_view_loss:
            return self.adaptive_view_layer_selector.finish_epoch(epoch)
        return None


def make_model(cfg, num_class, camera_num, view_num):
    return build_transformer(num_class, camera_num, view_num, cfg)
