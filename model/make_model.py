import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbones.vit_pytorch import vit_base_in, vit_ics_lup
from .cfot import CFOTModule
from .identity_evidence import identity_evidence_forward
from loss.fcrl_loss import FCRLLoss
from loss.cross_view_prototype_loss import CrossViewPrototypeLoss
from loss.cross_view_relational_loss import CrossViewRelationalLoss
from loss.transition_residual_dynamics_loss import TransitionResidualDynamicsLoss
from loss.progressive_view_residual_transport_loss import (
    ProgressiveViewResidualTransportLoss,
)
from loss.raw_token_partial_transport_loss import RawTokenPartialTransportLoss
from loss.adaptive_view_layer_selector import (
    AdaptiveViewLayerSelector,
    SemanticTransitionBoundarySelector,
)

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


def same_modality_cross_view_ranking_loss(
    features,
    labels,
    spectral_ids,
    view_ids,
    margin=0.20,
    temperature=0.10,
):
    """Hard same-spectral, opposite-view ranking on the current CLS stream."""
    normalized = F.normalize(features.float(), dim=-1)
    losses = []
    positive_values = []
    negative_values = []
    anchors = 0
    for spectral_id in spectral_ids.unique(sorted=True):
        modality_mask = spectral_ids.eq(spectral_id)
        modality_indices = modality_mask.nonzero(as_tuple=False).flatten()
        if modality_indices.numel() < 2:
            continue
        local_features = normalized[modality_indices]
        local_labels = labels[modality_indices]
        local_views = view_ids[modality_indices]
        similarity = local_features @ local_features.t()
        same_identity = local_labels[:, None].eq(local_labels[None, :])
        opposite_view = local_views[:, None].ne(local_views[None, :])
        positive_mask = same_identity & opposite_view
        negative_mask = (~same_identity) & opposite_view
        valid = positive_mask.any(dim=1) & negative_mask.any(dim=1)
        if not valid.any():
            continue
        hard_positive = similarity.masked_fill(
            ~positive_mask, float('inf')
        ).min(dim=1).values[valid]
        hard_negative = similarity.masked_fill(
            ~negative_mask, float('-inf')
        ).max(dim=1).values[valid]
        losses.append(
            float(temperature) * F.softplus(
                (
                    hard_negative
                    - hard_positive
                    + float(margin)
                ) / float(temperature)
            )
        )
        positive_values.append(hard_positive.detach())
        negative_values.append(hard_negative.detach())
        anchors += int(valid.sum())
    if not losses:
        zero = features.sum() * 0.0
        return zero, {
            'cross_view_loss': 0.0,
            'cross_view_anchors': 0,
            'positive_similarity': 0.0,
            'hard_negative_similarity': 0.0,
        }
    loss = torch.cat(losses).mean()
    return loss, {
        'cross_view_loss': float(loss.detach()),
        'cross_view_anchors': anchors,
        'positive_similarity': float(torch.cat(positive_values).mean()),
        'hard_negative_similarity': float(torch.cat(negative_values).mean()),
    }


class SharedChannelReliabilityHead(nn.Module):
    """Predict one reliability per feature coordinate with shared weights."""

    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, statistics):
        if statistics.ndim != 3 or statistics.size(-1) != 4:
            raise ValueError('channel statistics must have shape [batch, dim, 4]')
        return torch.sigmoid(self.net(statistics).squeeze(-1))


def channel_reliability_statistics(cls_feature, patch_tokens):
    normalized_cls = F.normalize(cls_feature.float(), dim=-1)
    normalized_patches = F.normalize(patch_tokens.float(), dim=-1)
    patch_mean = normalized_patches.mean(dim=1)
    patch_std = normalized_patches.std(dim=1, unbiased=False)
    patch_cls_disagreement = (
        normalized_patches - normalized_cls[:, None, :]
    ).abs().mean(dim=1)
    statistics = torch.stack(
        [normalized_cls, patch_mean, patch_std, patch_cls_disagreement], dim=-1
    )
    statistics = statistics - statistics.mean(dim=1, keepdim=True)
    return statistics / statistics.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


@torch.no_grad()
def same_modality_cross_view_channel_targets(
    features,
    labels,
    spectral_ids,
    view_ids,
    hard_negatives=5,
):
    """Stopped B/(B+W) targets mined only inside the current identity batch."""
    normalized = F.normalize(features.float(), dim=-1)
    sample_count = normalized.size(0)
    similarity = normalized @ normalized.t()
    same_identity = labels[:, None].eq(labels[None, :])
    same_modality = spectral_ids[:, None].eq(spectral_ids[None, :])
    opposite_view = view_ids[:, None].ne(view_ids[None, :])
    positive_mask = same_identity & same_modality & opposite_view
    negative_mask = (~same_identity) & same_modality & opposite_view
    positive_count = positive_mask.sum(dim=1)
    negative_count = negative_mask.sum(dim=1)
    valid = positive_count.gt(0) & negative_count.gt(0)

    positive = positive_mask.float() @ normalized
    positive = F.normalize(
        positive / positive_count.clamp_min(1).unsqueeze(1), dim=-1
    )
    if valid.any():
        count = min(
            int(hard_negatives),
            int(negative_count[valid].min().item()),
        )
    else:
        count = 1
    negative_similarity = similarity.masked_fill(~negative_mask, float('-inf'))
    negative_indices = negative_similarity.topk(k=count, dim=1).indices
    negative_features = normalized.index_select(
        0, negative_indices.reshape(-1)
    ).reshape(sample_count, count, normalized.size(1))
    within = (normalized - positive).square()
    between = (
        normalized[:, None, :] - negative_features
    ).square().median(dim=1).values
    target = between / (between + within + 1e-12)
    return target, valid


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg, factory):
        super(build_transformer, self).__init__()
        model_path = cfg.MODEL.PRETRAIN_PATH
        pretrain_choice = cfg.MODEL.PRETRAIN_CHOICE
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.in_planes = 768
        self.use_fcrl = cfg.MODEL.FCRL_LOSS_WEIGHT > 0
        self.fcrl_feature_layer = int(cfg.MODEL.FCRL_FEATURE_LAYER)
        self.use_transition_residual_gate = bool(
            cfg.MODEL.TRANSITION_RESIDUAL_GATE_ENABLED
        )
        self.use_progressive_view_residual_transport = bool(
            cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_ENABLED
        )
        self.use_backbone_view_loss = (
            cfg.MODEL.BACKBONE_VIEW_LOSS_WEIGHT > 0
            and not self.use_transition_residual_gate
        )
        if (
            self.use_transition_residual_gate
            and cfg.MODEL.BACKBONE_VIEW_LOSS_WEIGHT <= 0
        ):
            raise ValueError(
                'transition residual gate requires BACKBONE_VIEW_LOSS_WEIGHT > 0'
            )
        self.use_adaptive_view_layer_selection = bool(
            cfg.MODEL.BACKBONE_VIEW_ADAPTIVE_LAYER_SELECTION
        )
        self.use_soft_view_layer_weighting = bool(
            cfg.MODEL.BACKBONE_VIEW_SOFT_LAYER_WEIGHTING
        )
        self.use_transition_view_boundary_selection = bool(
            cfg.MODEL.BACKBONE_VIEW_TRANSITION_BOUNDARY_SELECTION
        )
        self.use_dynamic_transition_view_routing = bool(
            cfg.MODEL.BACKBONE_VIEW_TRANSITION_DYNAMIC_ROUTING
        )
        self.use_transition_view_tail_supervision = bool(
            cfg.MODEL.BACKBONE_VIEW_TRANSITION_TAIL_SUPERVISION
        )
        if (
            self.use_dynamic_transition_view_routing
            and not self.use_transition_view_boundary_selection
        ):
            raise ValueError(
                'dynamic transition routing requires transition boundary selection'
            )
        if (
            self.use_transition_view_tail_supervision
            and not self.use_transition_view_boundary_selection
        ):
            raise ValueError(
                'transition tail supervision requires transition boundary selection'
            )
        if self.use_adaptive_view_layer_selection and not self.use_backbone_view_loss:
            raise ValueError('adaptive view-layer selection requires BVL weight > 0')
        if self.use_soft_view_layer_weighting and not self.use_backbone_view_loss:
            raise ValueError('soft view-layer weighting requires BVL weight > 0')
        if (
            self.use_transition_view_boundary_selection
            and not self.use_backbone_view_loss
        ):
            raise ValueError('transition boundary selection requires BVL weight > 0')
        if sum((
            self.use_adaptive_view_layer_selection,
            self.use_soft_view_layer_weighting,
            self.use_transition_view_boundary_selection,
        )) > 1:
            raise ValueError(
                'hard adaptive, frozen soft and transition-boundary selection '
                'are mutually exclusive'
            )
        self.use_cross_view_relational_loss = (
            cfg.MODEL.CROSS_VIEW_RELATIONAL_LOSS_WEIGHT > 0
        )
        self.use_view_token_adapter = bool(cfg.MODEL.VIEW_TOKEN_ADAPTER_ENABLED)
        self.use_view_orthogonal_token = bool(
            cfg.MODEL.VIEW_ORTHOGONAL_TOKEN_ENABLED
        )
        if (
            self.use_view_orthogonal_token
            and cfg.MODEL.VIEW_ORTHOGONAL_TOKEN_LOSS_WEIGHT <= 0
        ):
            raise ValueError(
                'view orthogonal token requires a positive view loss weight'
            )
        self.use_cross_view_evidence_token = bool(
            cfg.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_ENABLED
        )
        if (
            self.use_cross_view_evidence_token
            and cfg.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_LOSS_WEIGHT <= 0
        ):
            raise ValueError(
                'cross-view evidence token requires a positive loss weight'
            )
        self.cross_view_evidence_token_margin = float(
            cfg.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_MARGIN
        )
        self.cross_view_evidence_token_temperature = float(
            cfg.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_TEMPERATURE
        )
        if self.cross_view_evidence_token_temperature <= 0:
            raise ValueError(
                'cross-view evidence token temperature must be positive'
            )
        self.use_view_canonical_pooling = bool(
            cfg.MODEL.VIEW_CANONICAL_POOLING_ENABLED
        )
        if self.use_view_canonical_pooling and not self.use_backbone_view_loss:
            raise ValueError(
                'view canonical pooling requires BACKBONE_VIEW_LOSS_WEIGHT > 0'
            )
        self.use_progressive_view_sidecar = bool(
            cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_ENABLED
        )
        self.use_view_cls_query_routing = bool(
            cfg.MODEL.VIEW_CLS_QUERY_ROUTING_ENABLED
        )
        self.use_patch_reliability = bool(
            cfg.MODEL.PATCH_RELIABILITY_ENABLED
        )
        self.use_channel_reliability = bool(
            cfg.MODEL.CHANNEL_RELIABILITY_ENABLED
        )
        self.use_cls_innovation_attention = bool(
            cfg.MODEL.CLS_INNOVATION_ATTENTION_ENABLED
        )
        self.cls_innovation_training_only = bool(
            cfg.MODEL.CLS_INNOVATION_TRAINING_ONLY
        )
        self.cls_innovation_cross_view_margin = float(
            cfg.MODEL.CLS_INNOVATION_CROSS_VIEW_MARGIN
        )
        self.cls_innovation_cross_view_temperature = float(
            cfg.MODEL.CLS_INNOVATION_CROSS_VIEW_TEMPERATURE
        )
        self.use_patch_view_router = bool(
            cfg.MODEL.PATCH_VIEW_ROUTER_ENABLED
        )
        self.use_progressive_view_coordinate_attention = bool(
            cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_ATTENTION_ENABLED
        )
        self.use_raw_token_partial_transport = bool(
            cfg.MODEL.RAW_TOKEN_PARTIAL_ENABLED
        )
        self.use_camera_token_transport = bool(
            cfg.MODEL.CAMERA_TOKEN_TRANSPORT_ENABLED
        )
        if self.use_progressive_view_residual_transport:
            if not self.use_backbone_view_loss:
                raise ValueError(
                    'progressive residual transport requires the fixed Block-8 BVL'
                )
            if cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_LOSS_WEIGHT <= 0:
                raise ValueError(
                    'progressive residual transport requires a positive loss weight'
                )
            if int(cfg.MODEL.BACKBONE_VIEW_LOSS_LAYER) != 8:
                raise ValueError(
                    'the controlled PVROT experiment requires Block-8 BVL'
                )
            if int(cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_START_LAYER) != 9:
                raise ValueError(
                    'PVROT must begin immediately after the Block-8 boundary'
                )
            if any((
                self.use_transition_residual_gate,
                self.use_cross_view_relational_loss,
                self.use_view_token_adapter,
                self.use_view_orthogonal_token,
                self.use_cross_view_evidence_token,
                self.use_view_canonical_pooling,
                self.use_progressive_view_sidecar,
                self.use_view_cls_query_routing,
                self.use_patch_reliability,
                self.use_channel_reliability,
                self.use_cls_innovation_attention,
                self.use_patch_view_router,
                self.use_progressive_view_coordinate_attention,
                self.use_raw_token_partial_transport,
                self.use_camera_token_transport,
            )):
                raise ValueError(
                    'PVROT keeps only fixed Block-8 BVL and spectral CFOT; '
                    'all other view/patch interventions must be disabled'
                )
        if self.use_view_orthogonal_token and any((
            self.use_cross_view_evidence_token,
            self.use_backbone_view_loss,
            self.use_cross_view_relational_loss,
            self.use_view_token_adapter,
            self.use_view_canonical_pooling,
            self.use_progressive_view_sidecar,
            self.use_view_cls_query_routing,
            self.use_patch_reliability,
            self.use_channel_reliability,
            self.use_cls_innovation_attention,
            self.use_patch_view_router,
            self.use_progressive_view_coordinate_attention,
            self.use_raw_token_partial_transport,
            self.use_camera_token_transport,
        )):
            raise ValueError(
                'view orthogonal token is a controlled intervention and must '
                'disable all other view/patch branches; spectral CFOT remains allowed'
            )
        if self.use_cross_view_evidence_token and any((
            self.use_view_orthogonal_token,
            self.use_backbone_view_loss,
            self.use_cross_view_relational_loss,
            self.use_view_token_adapter,
            self.use_view_canonical_pooling,
            self.use_progressive_view_sidecar,
            self.use_view_cls_query_routing,
            self.use_patch_reliability,
            self.use_channel_reliability,
            self.use_cls_innovation_attention,
            self.use_patch_view_router,
            self.use_progressive_view_coordinate_attention,
            self.use_raw_token_partial_transport,
            self.use_camera_token_transport,
        )):
            raise ValueError(
                'cross-view evidence token is a controlled intervention and '
                'must disable all other view/patch branches; spectral CFOT remains allowed'
            )
        if self.use_progressive_view_coordinate_attention and any((
            self.use_backbone_view_loss,
            self.use_cross_view_relational_loss,
            self.use_view_token_adapter,
            self.use_view_orthogonal_token,
            self.use_cross_view_evidence_token,
            self.use_view_canonical_pooling,
            self.use_progressive_view_sidecar,
            self.use_view_cls_query_routing,
            self.use_patch_reliability,
            self.use_cls_innovation_attention,
            self.use_patch_view_router,
            self.use_camera_token_transport,
            self.use_raw_token_partial_transport,
        )):
            raise ValueError(
                'PVCA is a controlled backbone intervention and must disable '
                'all other view/patch branches; spectral CFOT remains allowed'
            )
        if self.use_progressive_view_sidecar and (
            self.use_backbone_view_loss
            or self.use_cross_view_relational_loss
            or self.use_view_token_adapter
            or self.use_view_canonical_pooling
            or self.use_camera_token_transport
        ):
            raise ValueError(
                'progressive view sidecar control must disable BVL, CVRC, '
                'view-token adapter, canonical pooling and camera-token transport'
            )
        if (
            cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_LOSS_WEIGHT > 0
            and not self.use_progressive_view_sidecar
        ):
            raise ValueError('progressive sidecar loss requires the sidecar to be enabled')
        if self.use_view_cls_query_routing and (
            self.use_backbone_view_loss
            or self.use_cross_view_relational_loss
            or self.use_view_token_adapter
            or self.use_view_canonical_pooling
            or self.use_progressive_view_sidecar
            or self.use_camera_token_transport
        ):
            raise ValueError(
                'view CLS-query routing control must disable BVL, CVRC, '
                'view-token adapter, canonical pooling, PVSS and camera-token transport'
            )
        if self.use_patch_reliability and (
            self.use_backbone_view_loss
            or self.use_cross_view_relational_loss
            or self.use_view_token_adapter
            or self.use_view_canonical_pooling
            or self.use_progressive_view_sidecar
            or self.use_view_cls_query_routing
            or self.use_camera_token_transport
        ):
            raise ValueError(
                'patch reliability control must disable all other backbone-level '
                'view modules; CFOT remains allowed'
            )
        if self.use_cls_innovation_attention and (
            self.use_backbone_view_loss
            or self.use_cross_view_relational_loss
            or self.use_view_token_adapter
            or self.use_view_canonical_pooling
            or self.use_progressive_view_sidecar
            or self.use_view_cls_query_routing
            or self.use_patch_reliability
            or self.use_patch_view_router
            or self.use_camera_token_transport
            or self.use_raw_token_partial_transport
        ):
            raise ValueError(
                'CLS innovation attention must disable all other backbone-level '
                'view and patch modules; spectral CFOT remains allowed'
            )
        if self.use_patch_view_router and (
            self.use_backbone_view_loss
            or self.use_cross_view_relational_loss
            or self.use_view_token_adapter
            or self.use_view_canonical_pooling
            or self.use_progressive_view_sidecar
            or self.use_view_cls_query_routing
            or self.use_patch_reliability
            or self.use_camera_token_transport
            or self.use_raw_token_partial_transport
        ):
            raise ValueError(
                'patch-view routing must disable other backbone view modules '
                'and Raw128 OT; spectral CFOT remains allowed'
            )
        if self.use_view_canonical_pooling and (
            self.use_view_token_adapter
            or self.use_progressive_view_sidecar
            or self.use_view_cls_query_routing
            or self.use_camera_token_transport
            or self.use_adaptive_view_layer_selection
            or self.use_soft_view_layer_weighting
            or self.use_transition_view_boundary_selection
        ):
            raise ValueError(
                'view canonical pooling control must disable other view adapters, '
                'camera transport and adaptive layer selection'
            )
        configured_view_layers = cfg.MODEL.BACKBONE_VIEW_LOSS_LAYERS
        if isinstance(configured_view_layers, str):
            configured_view_layers = tuple(
                int(layer.strip())
                for layer in configured_view_layers.split(',')
                if layer.strip()
            )
        else:
            configured_view_layers = tuple(
                int(layer) for layer in configured_view_layers
            )
        self.backbone_view_loss_layers = (
            configured_view_layers
            if configured_view_layers
            else (int(cfg.MODEL.BACKBONE_VIEW_LOSS_LAYER),)
        )
        if self.use_transition_residual_gate:
            boundary_layer = int(
                cfg.MODEL.TRANSITION_RESIDUAL_GATE_BOUNDARY_LAYER
            )
            self.backbone_view_loss_layers = (
                boundary_layer,
                boundary_layer + 1,
            )
        if not self.backbone_view_loss_layers:
            raise ValueError('BACKBONE_VIEW_LOSS_LAYERS must not be empty')
        if len(set(self.backbone_view_loss_layers)) != len(self.backbone_view_loss_layers):
            raise ValueError('BACKBONE_VIEW_LOSS_LAYERS must be unique')
        if (
            self.use_view_canonical_pooling
            and self.backbone_view_loss_layers
            != (int(cfg.MODEL.VIEW_CANONICAL_POOLING_LAYER),)
        ):
            raise ValueError(
                'canonical pooling and backbone view loss must use the same layer'
            )
        self.use_cfot = bool(cfg.MODEL.CFOT_ENABLED) and cfg.MODEL.CFOT_LOSS_WEIGHT > 0
        if self.use_channel_reliability and (
            not self.use_cfot
            or not cfg.MODEL.CFOT_USE_SPECTRAL
            or cfg.MODEL.CFOT_USE_VIEW
        ):
            raise ValueError(
                'channel reliability control requires spectral-only CFOT'
            )
        if self.use_channel_reliability and any((
            self.use_backbone_view_loss,
            self.use_cross_view_relational_loss,
            self.use_view_token_adapter,
            self.use_view_canonical_pooling,
            self.use_progressive_view_sidecar,
            self.use_view_cls_query_routing,
            self.use_patch_reliability,
            self.use_cls_innovation_attention,
            self.use_patch_view_router,
            self.use_camera_token_transport,
            self.use_raw_token_partial_transport,
            self.use_progressive_view_coordinate_attention,
        )):
            raise ValueError(
                'channel reliability is a controlled intervention and must '
                'disable other view/patch branches'
            )
        self.last_cfot_loss = None
        self.last_cfot_stats = {}
        self.last_backbone_view_loss = None
        self.last_backbone_view_stats = {}
        self.last_cross_view_relational_loss = None
        self.last_cross_view_relational_stats = {}
        self.last_progressive_view_sidecar_loss = None
        self.last_progressive_view_sidecar_stats = {}
        self.last_view_cls_query_routing_stats = {}
        self.last_patch_reliability_loss = None
        self.last_patch_reliability_stats = {}
        self.last_channel_reliability_loss = None
        self.last_channel_reliability_stats = {}
        self.last_cls_innovation_attention_loss = None
        self.last_cls_innovation_attention_stats = {}
        self.last_raw_token_partial_loss = None
        self.last_raw_token_partial_stats = {}
        self.last_view_orthogonal_token_loss = None
        self.last_view_orthogonal_token_stats = {}
        self.last_cross_view_evidence_token_loss = None
        self.last_cross_view_evidence_token_stats = {}
        self.last_progressive_view_residual_transport_loss = None
        self.last_progressive_view_residual_transport_stats = {}

        print('using Transformer_type: {} as a backbone'.format(cfg.MODEL.TRANSFORMER_TYPE))

        if cfg.MODEL.SIE_CAMERA:
            camera_num = camera_num
        else:
            camera_num = 0
        if cfg.MODEL.SIE_VIEW:
            view_num = view_num
        else:
            view_num = 0

        self.base=factory[cfg.MODEL.TRANSFORMER_TYPE](img_size=cfg.INPUT.SIZE_TRAIN, sie_xishu=cfg.MODEL.SIE_COE,
                                                        camera=camera_num, view=view_num, stride_size=cfg.MODEL.STRIDE_SIZE, drop_path_rate=cfg.MODEL.DROP_PATH,
                                                        drop_rate= cfg.MODEL.DROP_OUT,
                                                        attn_drop_rate=cfg.MODEL.ATT_DROP_RATE)

        if pretrain_choice == 'imagenet':
            self.base.load_param(model_path)
            print('Loading pretrained model......from {}'.format(model_path))
        self.base.configure_transition_residual_gate(
            enabled=self.use_transition_residual_gate,
            boundary_layer=cfg.MODEL.TRANSITION_RESIDUAL_GATE_BOUNDARY_LAYER,
            max_modulation=cfg.MODEL.TRANSITION_RESIDUAL_GATE_MAX_MODULATION,
        )
        self.base.configure_progressive_view_residual_transport(
            enabled=self.use_progressive_view_residual_transport,
            start_layer=(
                cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_START_LAYER
            ),
            end_layer=(
                cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_END_LAYER
            ),
        )
        self.base.configure_view_token_adapter(
            enabled=self.use_view_token_adapter,
            layer=cfg.MODEL.VIEW_TOKEN_ADAPTER_LAYER,
            rank=cfg.MODEL.VIEW_TOKEN_ADAPTER_RANK,
            max_relative_norm=cfg.MODEL.VIEW_TOKEN_ADAPTER_MAX_RELATIVE_NORM,
        )
        self.base.configure_view_orthogonal_token(
            enabled=self.use_view_orthogonal_token,
            stop_gradient=cfg.MODEL.VIEW_ORTHOGONAL_TOKEN_STOP_GRADIENT,
        )
        self.base.configure_cross_view_evidence_token(
            enabled=self.use_cross_view_evidence_token,
        )
        self.base.configure_view_canonical_pooling(
            enabled=self.use_view_canonical_pooling,
            layer=cfg.MODEL.VIEW_CANONICAL_POOLING_LAYER,
            num_queries=cfg.MODEL.VIEW_CANONICAL_POOLING_NUM_QUERIES,
            rank=cfg.MODEL.VIEW_CANONICAL_POOLING_RANK,
            max_relative_norm=(
                cfg.MODEL.VIEW_CANONICAL_POOLING_MAX_RELATIVE_NORM
            ),
            view_dropout=cfg.MODEL.VIEW_CANONICAL_POOLING_VIEW_DROPOUT,
            final_cls=cfg.MODEL.VIEW_CANONICAL_POOLING_FINAL_CLS,
            attention_temperature=(
                cfg.MODEL.VIEW_CANONICAL_POOLING_ATTENTION_TEMPERATURE
            ),
        )
        self.base.configure_progressive_view_sidecar(
            enabled=self.use_progressive_view_sidecar,
            num_tokens=cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_NUM_TOKENS,
            rank=cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_RANK,
            max_relative_norm=(
                cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_MAX_RELATIVE_NORM
            ),
        )
        self.base.configure_view_cls_query_routing(
            enabled=self.use_view_cls_query_routing,
            view_dropout=cfg.MODEL.VIEW_CLS_QUERY_DROPOUT,
        )
        self.base.configure_patch_reliability(
            enabled=self.use_patch_reliability,
            hidden_dim=cfg.MODEL.PATCH_RELIABILITY_HIDDEN_DIM,
            bias_strength=cfg.MODEL.PATCH_RELIABILITY_BIAS_STRENGTH,
            min_occluded_fraction=(
                cfg.MODEL.PATCH_RELIABILITY_MIN_OCCLUDED_FRACTION
            ),
            max_occluded_fraction=(
                cfg.MODEL.PATCH_RELIABILITY_MAX_OCCLUDED_FRACTION
            ),
        )
        self.base.configure_cls_innovation_attention(
            enabled=self.use_cls_innovation_attention,
            hidden_dim=cfg.MODEL.CLS_INNOVATION_HIDDEN_DIM,
            bias_strength=cfg.MODEL.CLS_INNOVATION_BIAS_STRENGTH,
        )
        self.base.configure_patch_view_router(
            enabled=self.use_patch_view_router,
            max_strength=cfg.MODEL.PATCH_VIEW_ROUTER_MAX_STRENGTH,
        )
        self.base.configure_progressive_view_coordinate_attention(
            enabled=self.use_progressive_view_coordinate_attention,
            num_cameras=cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_NUM_CAMERAS,
            hidden_dim=cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_HIDDEN_DIM,
            max_offset=cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_MAX_OFFSET,
            max_attention_bias=(
                cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_MAX_ATTENTION_BIAS
            ),
            ground_reference_weight=(
                cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_GROUND_REFERENCE_WEIGHT
            ),
            layer_tangent_scale=(
                cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_LAYER_TANGENT_SCALE
            ),
        )
        self.base.configure_camera_token_transport(
            enabled=self.use_camera_token_transport,
            num_cameras=cfg.MODEL.CAMERA_TOKEN_TRANSPORT_NUM_CAMERAS,
            aerial_only=cfg.MODEL.CAMERA_TOKEN_TRANSPORT_AERIAL_ONLY,
            max_angle_degrees=cfg.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_ANGLE_DEGREES,
            max_log_scale=cfg.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_LOG_SCALE,
            max_translation=cfg.MODEL.CAMERA_TOKEN_TRANSPORT_MAX_TRANSLATION,
        )
        if (
            self.use_adaptive_view_layer_selection
            or self.use_soft_view_layer_weighting
            or self.use_transition_view_boundary_selection
        ):
            self.backbone_view_loss_layers = tuple(
                range(1, len(self.base.blocks) + 1)
            )

        self.num_classes = num_classes

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        if self.use_view_orthogonal_token:
            self.view_orthogonal_classifier = nn.Linear(
                self.in_planes, 2, bias=False
            )
            self.view_orthogonal_classifier.apply(weights_init_classifier)
        if self.use_cfot:
            self.cfot = CFOTModule(
                feature_dim=self.in_planes,
                num_classes=self.num_classes,
                num_spectral=3,
                num_views=2,
                use_spectral=cfg.MODEL.CFOT_USE_SPECTRAL,
                use_view=cfg.MODEL.CFOT_USE_VIEW,
                num_reflections=cfg.MODEL.CFOT_NUM_REFLECTIONS,
                orthogonal_param=cfg.MODEL.CFOT_ORTHOGONAL_PARAM,
                learn_reference_maps=cfg.MODEL.CFOT_LEARN_REFERENCE_MAPS,
                canonicalizer=cfg.MODEL.CFOT_CANONICALIZER,
                canonical_mlp_hidden_dim=cfg.MODEL.CFOT_CANONICAL_MLP_HIDDEN_DIM,
                canonical_mlp_preserve_norm=cfg.MODEL.CFOT_CANONICAL_MLP_PRESERVE_NORM,
                transform_mode=cfg.MODEL.CFOT_TRANSFORM_MODE,
                view_first=cfg.MODEL.CFOT_VIEW_FIRST,
                map_grad_route=cfg.MODEL.CFOT_MAP_GRAD_ROUTE,
                map_main_grad_scale=cfg.MODEL.CFOT_MAP_MAIN_GRAD_SCALE,
                spectral_main_grad_scale=cfg.MODEL.CFOT_SPECTRAL_MAIN_GRAD_SCALE,
                view_main_grad_scale=cfg.MODEL.CFOT_VIEW_MAIN_GRAD_SCALE,
                prototype_momentum=cfg.MODEL.CFOT_PROTOTYPE_MOMENTUM,
                consistency_weight=cfg.MODEL.CFOT_CONSISTENCY_WEIGHT,
                consistency_group_by_view=cfg.MODEL.CFOT_CONSISTENCY_GROUP_BY_VIEW,
                transport_weight=cfg.MODEL.CFOT_TRANSPORT_WEIGHT,
                commutator_weight=cfg.MODEL.CFOT_COMMUTATOR_WEIGHT,
                tir_residual_enabled=cfg.MODEL.CFOT_TIR_RESIDUAL_ENABLED,
                tir_residual_rank=cfg.MODEL.CFOT_TIR_RESIDUAL_RANK,
                tir_residual_scale=cfg.MODEL.CFOT_TIR_RESIDUAL_SCALE,
                tir_residual_weight=cfg.MODEL.CFOT_TIR_RESIDUAL_WEIGHT,
                tir_spectral_id=cfg.MODEL.CFOT_TIR_SPECTRAL_ID,
                spectral_residual_enabled=cfg.MODEL.CFOT_SPECTRAL_RESIDUAL_ENABLED,
                spectral_residual_rank=cfg.MODEL.CFOT_SPECTRAL_RESIDUAL_RANK,
                spectral_residual_scale=cfg.MODEL.CFOT_SPECTRAL_RESIDUAL_SCALE,
                spectral_residual_weight=cfg.MODEL.CFOT_SPECTRAL_RESIDUAL_WEIGHT,
                center_align_enabled=cfg.MODEL.CFOT_CENTER_ALIGN_ENABLED,
                center_align_ref_spectral_id=cfg.MODEL.CFOT_CENTER_ALIGN_REF_SPECTRAL_ID,
                center_align_ref_view_id=cfg.MODEL.CFOT_CENTER_ALIGN_REF_VIEW_ID,
                center_align_momentum=cfg.MODEL.CFOT_CENTER_ALIGN_MOMENTUM,
                center_align_update_in_eval=cfg.MODEL.CFOT_CENTER_ALIGN_UPDATE_IN_EVAL,
                tir_rgb_align_weight=cfg.MODEL.CFOT_TIR_RGB_ALIGN_WEIGHT,
                tir_nir_align_weight=cfg.MODEL.CFOT_TIR_NIR_ALIGN_WEIGHT,
                tir_hard_contrast_weight=cfg.MODEL.CFOT_TIR_HARD_CONTRAST_WEIGHT,
                tir_hard_contrast_margin=cfg.MODEL.CFOT_TIR_HARD_CONTRAST_MARGIN,
                tir_teacher_weight=cfg.MODEL.CFOT_TIR_TEACHER_WEIGHT,
                tir_teacher_temperature=cfg.MODEL.CFOT_TIR_TEACHER_TEMPERATURE,
                ccpc_weight=cfg.MODEL.CFOT_CCPC_WEIGHT,
                ccpc_tau=cfg.MODEL.CFOT_CCPC_TAU,
                ccpc_queue_size=cfg.MODEL.CFOT_CCPC_QUEUE_SIZE,
                ccpc_topk_neg=cfg.MODEL.CFOT_CCPC_TOPK_NEG,
                ccpc_anchor_spectral_id=cfg.MODEL.CFOT_CCPC_ANCHOR_SPECTRAL_ID,
                ccpc_target_spectral_id=cfg.MODEL.CFOT_CCPC_TARGET_SPECTRAL_ID,
                dccpc_weight=cfg.MODEL.CFOT_DCCPC_WEIGHT,
                dccpc_tau=cfg.MODEL.CFOT_DCCPC_TAU,
                dccpc_queue_size=cfg.MODEL.CFOT_DCCPC_QUEUE_SIZE,
                dccpc_graph_k=cfg.MODEL.CFOT_DCCPC_GRAPH_K,
                dccpc_anchor_k=cfg.MODEL.CFOT_DCCPC_ANCHOR_K,
                dccpc_diffusion_steps=cfg.MODEL.CFOT_DCCPC_DIFFUSION_STEPS,
                dccpc_topk_neg=cfg.MODEL.CFOT_DCCPC_TOPK_NEG,
                dccpc_graph_update_interval=cfg.MODEL.CFOT_DCCPC_GRAPH_UPDATE_INTERVAL,
                dccpc_min_queue=cfg.MODEL.CFOT_DCCPC_MIN_QUEUE,
                dccpc_anchor_spectral_id=cfg.MODEL.CFOT_DCCPC_ANCHOR_SPECTRAL_ID,
                dccpc_target_spectral_id=cfg.MODEL.CFOT_DCCPC_TARGET_SPECTRAL_ID,
                smd_weight=cfg.MODEL.CFOT_SMD_WEIGHT,
                smd_mode=cfg.MODEL.CFOT_SMD_MODE,
                smd_hybrid_alpha=cfg.MODEL.CFOT_SMD_HYBRID_ALPHA,
                smd_tau=cfg.MODEL.CFOT_SMD_TAU,
                smd_queue_size=cfg.MODEL.CFOT_SMD_QUEUE_SIZE,
                smd_graph_k=cfg.MODEL.CFOT_SMD_GRAPH_K,
                smd_anchor_k=cfg.MODEL.CFOT_SMD_ANCHOR_K,
                smd_diffusion_steps=cfg.MODEL.CFOT_SMD_DIFFUSION_STEPS,
                smd_min_queue=cfg.MODEL.CFOT_SMD_MIN_QUEUE,
                eigc_weight=cfg.MODEL.CFOT_EIGC_WEIGHT,
                eigc_tau=cfg.MODEL.CFOT_EIGC_TAU,
                eigc_hybrid_alpha=cfg.MODEL.CFOT_EIGC_HYBRID_ALPHA,
                eigc_topk_neg=cfg.MODEL.CFOT_EIGC_TOPK_NEG,
                eigc_min_queue=cfg.MODEL.CFOT_EIGC_MIN_QUEUE,
                eigc_entropy_bisection_steps=(
                    cfg.MODEL.CFOT_EIGC_ENTROPY_BISECTION_STEPS
                ),
                imc_weight=cfg.MODEL.CFOT_IMC_WEIGHT,
                imc_tau=cfg.MODEL.CFOT_IMC_TAU,
                imc_diffusion_steps=cfg.MODEL.CFOT_IMC_DIFFUSION_STEPS,
                imc_leak_weight=cfg.MODEL.CFOT_IMC_LEAK_WEIGHT,
                imc_isometry_weight=cfg.MODEL.CFOT_IMC_ISOMETRY_WEIGHT,
                spd_enabled=cfg.MODEL.CFOT_SPD_ENABLED,
                spd_rank=cfg.MODEL.CFOT_SPD_RANK,
                spd_max_log_scale=cfg.MODEL.CFOT_SPD_MAX_LOG_SCALE,
                spd_mode=cfg.MODEL.CFOT_SPD_MODE,
                tcr_enabled=cfg.MODEL.CFOT_TCR_ENABLED,
                tcr_rank=cfg.MODEL.CFOT_TCR_RANK,
                tcr_scale=cfg.MODEL.CFOT_TCR_SCALE,
                tcr_weight=cfg.MODEL.CFOT_TCR_WEIGHT,
                tcr_max_angle=cfg.MODEL.CFOT_TCR_MAX_ANGLE,
                tcr_grad_route=cfg.MODEL.CFOT_TCR_GRAD_ROUTE,
                cim_weight=cfg.MODEL.CFOT_CIM_WEIGHT,
                cim_margin_gain=cfg.MODEL.CFOT_CIM_MARGIN_GAIN,
                interaction_enabled=cfg.MODEL.CFOT_INTERACTION_ENABLED,
                interaction_rank=cfg.MODEL.CFOT_INTERACTION_RANK,
                interaction_scale=cfg.MODEL.CFOT_INTERACTION_SCALE,
                interaction_weight=cfg.MODEL.CFOT_INTERACTION_WEIGHT,
            )
        if self.use_channel_reliability:
            self.channel_reliability_head = SharedChannelReliabilityHead(
                hidden_dim=cfg.MODEL.CHANNEL_RELIABILITY_HIDDEN_DIM,
            )
            self.channel_reliability_hard_negatives = int(
                cfg.MODEL.CHANNEL_RELIABILITY_HARD_NEGATIVES
            )
        if self.use_fcrl:
            self.fcrl_loss = FCRLLoss(
                self.in_planes,
                hidden_channels=cfg.MODEL.FCRL_HIDDEN_CHANNELS,
                mode=cfg.MODEL.FCRL_MODE,
                lambda_high=cfg.MODEL.FCRL_LAMBDA_HIGH,
                temperature=cfg.MODEL.FCRL_TEMPERATURE,
                high_cutoff=cfg.MODEL.FCRL_HIGH_CUTOFF,
                use_learnable_mask=cfg.MODEL.FCRL_USE_LEARNABLE_MASK,
                same_view_only=cfg.MODEL.FCRL_SAME_VIEW_ONLY,
            )
        if self.use_backbone_view_loss:
            self.backbone_view_loss = CrossViewPrototypeLoss(
                temperature=cfg.MODEL.BACKBONE_VIEW_LOSS_TEMPERATURE,
            )
            if self.use_transition_view_boundary_selection:
                self.adaptive_view_layer_selector = (
                    SemanticTransitionBoundarySelector(
                        num_layers=len(self.backbone_view_loss_layers),
                        feature_dim=self.in_planes,
                        num_classes=self.num_classes,
                        num_modalities=3,
                        folds=cfg.MODEL.BACKBONE_VIEW_TRANSITION_FOLDS,
                        partition_seeds=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_PARTITION_SEEDS
                        ),
                        min_score_epoch=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_MIN_SCORE_EPOCH
                        ),
                        stability_epochs=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_STABILITY_EPOCHS
                        ),
                        deadline_epoch=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_DEADLINE_EPOCH
                        ),
                        macro_vote_fraction=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_MACRO_VOTE_FRACTION
                        ),
                        modality_vote_fraction=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_VOTE_FRACTION
                        ),
                        modality_total_vote_fraction=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_MODALITY_TOTAL_FRACTION
                        ),
                        dynamic_routing=(
                            cfg.MODEL.BACKBONE_VIEW_TRANSITION_DYNAMIC_ROUTING
                        ),
                    )
                )
            elif self.use_adaptive_view_layer_selection or self.use_soft_view_layer_weighting:
                self.adaptive_view_layer_selector = AdaptiveViewLayerSelector(
                    num_layers=len(self.backbone_view_loss_layers),
                    momentum=cfg.MODEL.BACKBONE_VIEW_ADAPTIVE_EMA_MOMENTUM,
                    soft_freeze_epoch=(
                        cfg.MODEL.BACKBONE_VIEW_SOFT_FREEZE_EPOCH
                        if self.use_soft_view_layer_weighting
                        else 0
                    ),
                )
        if self.use_transition_residual_gate:
            self.transition_residual_dynamics_loss = (
                TransitionResidualDynamicsLoss(
                    preserve_weight=(
                        cfg.MODEL.TRANSITION_RESIDUAL_PRESERVE_WEIGHT
                    ),
                )
            )
        if self.use_progressive_view_residual_transport:
            self.progressive_view_residual_transport_loss = (
                ProgressiveViewResidualTransportLoss()
            )
        if self.use_cross_view_relational_loss:
            self.cross_view_relational_loss = CrossViewRelationalLoss(
                num_classes=self.num_classes,
                feature_dim=self.in_planes,
                momentum=cfg.MODEL.CROSS_VIEW_RELATIONAL_MOMENTUM,
                temperature=cfg.MODEL.CROSS_VIEW_RELATIONAL_TEMPERATURE,
                topk=cfg.MODEL.CROSS_VIEW_RELATIONAL_TOPK,
                confidence_margin=cfg.MODEL.CROSS_VIEW_RELATIONAL_CONFIDENCE_MARGIN,
                hardness_temperature=(
                    cfg.MODEL.CROSS_VIEW_RELATIONAL_HARDNESS_TEMPERATURE
                ),
            )
        if self.use_raw_token_partial_transport:
            self.raw_token_partial_loss = RawTokenPartialTransportLoss(
                margin=cfg.MODEL.RAW_TOKEN_PARTIAL_MARGIN,
                temperature=cfg.MODEL.RAW_TOKEN_PARTIAL_TEMPERATURE,
                dustbin_mass=cfg.MODEL.RAW_TOKEN_PARTIAL_DUSTBIN_MASS,
                dustbin_cost=cfg.MODEL.RAW_TOKEN_PARTIAL_DUSTBIN_COST,
                sinkhorn_epsilon=cfg.MODEL.RAW_TOKEN_PARTIAL_SINKHORN_EPSILON,
                sinkhorn_iterations=cfg.MODEL.RAW_TOKEN_PARTIAL_SINKHORN_ITERS,
                cls_distill_weight=cfg.MODEL.RAW_TOKEN_CLS_DISTILL_WEIGHT,
                cls_distill_temperature=(
                    cfg.MODEL.RAW_TOKEN_CLS_DISTILL_TEMPERATURE
                ),
                cls_distill_min_margin=(
                    cfg.MODEL.RAW_TOKEN_CLS_DISTILL_MIN_MARGIN
                ),
            )
        if self.use_progressive_view_sidecar:
            self.progressive_view_sidecar_loss = CrossViewPrototypeLoss(
                temperature=cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_TEMPERATURE,
            )

    def _canonicalize_patch_tokens(
        self,
        patch_tokens,
        spectral_ids,
        view_ids,
    ):
        batch, patches, feature_dim = patch_tokens.shape
        return self.cfot.to_retrieval_space(
            patch_tokens.reshape(batch * patches, feature_dim),
            spectral_ids.repeat_interleave(patches),
            view_ids.repeat_interleave(patches),
        ).reshape(batch, patches, feature_dim)

    def _apply_channel_reliability(
        self,
        global_feat,
        patch_tokens,
        labels,
        spectral_ids,
        view_ids,
        scale,
    ):
        canonical_patches = self._canonicalize_patch_tokens(
            patch_tokens, spectral_ids, view_ids
        )
        # Keep the tiny reliability branch in FP32.  With the default initial
        # GradScaler, the main-loss derivative through a half-precision sigmoid
        # can overflow even though the corresponding unscaled gradient is
        # finite.  The ViT and the dense Cayley path remain under outer AMP.
        with torch.cuda.amp.autocast(enabled=False):
            statistics = channel_reliability_statistics(
                global_feat.float(), canonical_patches.float()
            )
            reliability = self.channel_reliability_head(statistics)
            relative_reliability = reliability / reliability.mean(
                dim=1, keepdim=True
            ).clamp_min(1e-6)
            effective_weight = (
                1.0
                + float(scale) * (relative_reliability - 1.0)
            ).clamp_min(1e-4)
            refined_float = global_feat.float() * effective_weight.sqrt()

            loss = None
            target_mean = 0.0
            target_std = 0.0
            valid_count = 0
            if self.training:
                target, valid = same_modality_cross_view_channel_targets(
                    global_feat.detach(),
                    labels,
                    spectral_ids,
                    view_ids,
                    hard_negatives=self.channel_reliability_hard_negatives,
                )
                valid_count = int(valid.sum())
                if valid.any():
                    loss = F.smooth_l1_loss(
                        reliability[valid], target[valid].float()
                    )
                    target_mean = float(target[valid].mean())
                    target_std = float(target[valid].std(unbiased=False))
                else:
                    loss = reliability.sum() * 0.0
        refined = refined_float.to(global_feat.dtype)
        stats = {
            'loss': 0.0 if loss is None else float(loss.detach()),
            'valid_samples': valid_count,
            'reliability_mean': float(reliability.detach().mean()),
            'reliability_std': float(reliability.detach().std(unbiased=False)),
            'target_mean': target_mean,
            'target_std': target_std,
            'feature_relative_change': float(
                (refined.detach().float() - global_feat.detach().float()).norm(dim=1).mean()
                / global_feat.detach().float().norm(dim=1).mean().clamp_min(1e-12)
            ),
            'scale': float(scale),
        }
        return refined, loss, stats

    def forward(
        self,
        x=None,
        label=None,
        camids=None,
        mode=0,
        cfot_ccpc_scale=1.0,
        cfot_dccpc_scale=1.0,
        cfot_smd_scale=1.0,
        cfot_eigc_scale=1.0,
        cfot_update_center_align=True,
        patch_reliability_scale=1.0,
        channel_reliability_scale=1.0,
        patch_view_router_scale=1.0,
        cls_innovation_attention_scale=1.0,
        transition_residual_gate_scale=1.0,
        progressive_view_residual_transport_scale=1.0,
        return_cfot_loss=False,
        identity_evidence_pack=None,
    ):
        if identity_evidence_pack is not None:
            # Keep the established main path and its return contract unchanged
            # for every call without an evidence pack, including inference.
            call_args = {key: value for key, value in locals().items()
                         if key not in ('self', 'identity_evidence_pack')}
            if mode != 0 or not self.training:
                raise ValueError('identity evidence packs are training-only')
            evidence_loss, evidence_stats = identity_evidence_forward(self, identity_evidence_pack)
            outputs = self.forward(**call_args)
            self.last_identity_evidence_stats = evidence_stats
            return (*outputs, evidence_loss)
        if (
            self.use_cls_innovation_attention
            and self.cls_innovation_training_only
            and not self.training
        ):
            self.base.cls_innovation_attention_scale = 0.0
        if self.use_transition_residual_gate:
            self.base.transition_residual_gate_scale = float(
                transition_residual_gate_scale
            )
        if self.use_progressive_view_residual_transport:
            self.base.progressive_view_residual_transport_scale = float(
                progressive_view_residual_transport_scale
            )
        if mode==0:
            num_modalities = len(x)
            x = torch.cat(list(x), dim=0)
            fcrl_loss = None
            self.last_backbone_view_loss = None
            self.last_backbone_view_stats = {}
            self.last_cross_view_relational_loss = None
            self.last_cross_view_relational_stats = {}
            self.last_progressive_view_sidecar_loss = None
            self.last_progressive_view_sidecar_stats = {}
            self.last_view_cls_query_routing_stats = {}
            self.last_patch_reliability_loss = None
            self.last_patch_reliability_stats = {}
            self.last_channel_reliability_loss = None
            self.last_channel_reliability_stats = {}
            self.last_cls_innovation_attention_loss = None
            self.last_cls_innovation_attention_stats = {}
            self.last_raw_token_partial_loss = None
            self.last_raw_token_partial_stats = {}
            self.last_view_orthogonal_token_loss = None
            self.last_view_orthogonal_token_stats = {}
            self.last_cross_view_evidence_token_loss = None
            self.last_cross_view_evidence_token_stats = {}
            self.last_progressive_view_residual_transport_loss = None
            self.last_progressive_view_residual_transport_stats = {}
            self.last_progressive_view_coordinate_loss = None
            self.last_progressive_view_coordinate_stats = {}
            self.last_cfot_loss = None
            self.last_cfot_stats = {}
            self.last_cfot_center_batch = None
            labels = label.repeat(num_modalities)
            spectral_ids = torch.cat([
                torch.full_like(label, modality_index)
                for modality_index in range(num_modalities)
            ], dim=0)
            camera_ids = torch.cat(camids, dim=0)
            view_ids = camera_ids.ge(5).long()
            if self.training and self.use_patch_reliability:
                self.base.patch_reliability_scale = float(
                    patch_reliability_scale
                )
                (
                    self.last_patch_reliability_loss,
                    self.last_patch_reliability_stats,
                ) = self.base.patch_reliability_auxiliary_loss(
                    x, camera_ids
                )
            if self.use_patch_view_router:
                self.base.patch_view_router_scale = float(
                    patch_view_router_scale
                )
            if self.use_cls_innovation_attention:
                effective_innovation_scale = float(
                    cls_innovation_attention_scale
                )
                if self.cls_innovation_training_only and not self.training:
                    effective_innovation_scale = 0.0
                self.base.cls_innovation_attention_scale = (
                    effective_innovation_scale
                )
            final_patch_tokens = None
            if self.use_cross_view_evidence_token:
                global_feat, evidence_feature = (
                    self.base.forward_with_cross_view_evidence_token(
                        x, camera_ids
                    )
                )
                self.last_cross_view_evidence_token_stats = dict(
                    self.base.last_cross_view_evidence_token_stats
                )
                if self.training:
                    (
                        self.last_cross_view_evidence_token_loss,
                        evidence_loss_stats,
                    ) = same_modality_cross_view_ranking_loss(
                        evidence_feature,
                        labels,
                        spectral_ids,
                        view_ids,
                        margin=self.cross_view_evidence_token_margin,
                        temperature=(
                            self.cross_view_evidence_token_temperature
                        ),
                    )
                    self.last_cross_view_evidence_token_stats.update(
                        evidence_loss_stats
                    )
            elif self.use_view_orthogonal_token:
                global_feat, view_feature, _ = (
                    self.base.forward_with_view_orthogonal_token(x, camera_ids)
                )
                view_logits = self.view_orthogonal_classifier(view_feature)
                if self.training:
                    self.last_view_orthogonal_token_loss = F.cross_entropy(
                        view_logits.float(), view_ids
                    )
                self.last_view_orthogonal_token_stats = dict(
                    self.base.last_view_orthogonal_token_stats
                )
                self.last_view_orthogonal_token_stats['view_accuracy'] = float(
                    view_logits.detach().argmax(dim=1).eq(view_ids).float().mean()
                )
                self.last_view_orthogonal_token_stats['loss'] = (
                    0.0
                    if self.last_view_orthogonal_token_loss is None
                    else float(self.last_view_orthogonal_token_loss.detach())
                )
            elif (
                (self.training and self.use_raw_token_partial_transport)
                or self.use_channel_reliability
            ):
                global_feat, final_patch_tokens = self.base.forward_with_final_tokens(
                    x, camera_ids
                )
            elif self.use_view_cls_query_routing:
                global_feat = self.base.forward_with_view_cls_query_routing(
                    x, view_ids, camera_ids
                )
                self.last_view_cls_query_routing_stats = dict(
                    self.base.last_view_cls_query_routing_stats
                )
            elif self.use_progressive_view_sidecar:
                global_feat, sidecar_summary = (
                    self.base.forward_with_progressive_view_sidecar(
                        x, view_ids, camera_ids
                    )
                )
                self.last_progressive_view_sidecar_stats = dict(
                    self.base.last_progressive_view_sidecar_stats
                )
                if self.training:
                    self.last_progressive_view_sidecar_loss = (
                        self.progressive_view_sidecar_loss(
                            sidecar_summary, labels, spectral_ids, view_ids
                        )
                    )
                    self.last_progressive_view_sidecar_stats.update(
                        self.progressive_view_sidecar_loss.last_stats
                    )
            elif self.training and self.use_fcrl:
                global_feat, fcrl_feat_map = self.base.forward_with_feature_map(
                    x, self.fcrl_feature_layer, camera_ids
                )
                fcrl_loss = self.fcrl_loss(
                    fcrl_feat_map, labels, spectral_ids + 1, view_ids
                )
            elif self.training and (
                self.use_backbone_view_loss
                or self.use_transition_residual_gate
                or self.use_view_token_adapter
                or self.use_view_canonical_pooling
                or self.use_camera_token_transport
            ):
                canonical_stats = {}
                if self.use_view_canonical_pooling:
                    global_feat, canonical_loss_feature = (
                        self.base.forward_with_view_canonical_pooling(
                            x, view_ids, camera_ids
                        )
                    )
                    intermediate_clses = (canonical_loss_feature,)
                    canonical_stats = dict(
                        self.base.last_view_canonical_pooling_stats
                    )
                elif self.use_view_token_adapter:
                    global_feat, intermediate_clses = self.base.forward_with_view_adapter(
                        x, view_ids, self.backbone_view_loss_layers, camera_ids
                    )
                else:
                    global_feat, intermediate_clses = self.base.forward_with_intermediate_clses(
                        x, self.backbone_view_loss_layers, camera_ids
                    )
                if self.use_transition_residual_gate:
                    if len(intermediate_clses) != 2:
                        raise RuntimeError(
                            'transition residual gate requires boundary and next CLS'
                        )
                    self.last_backbone_view_loss = (
                        self.transition_residual_dynamics_loss(
                            intermediate_clses[0],
                            intermediate_clses[1],
                            labels,
                            spectral_ids,
                            view_ids,
                        )
                    )
                    self.last_backbone_view_stats = dict(
                        self.transition_residual_dynamics_loss.last_stats
                    )
                    self.last_backbone_view_stats.update(
                        self.base.last_transition_residual_gate_stats
                    )
                    self.last_backbone_view_stats['layers'] = (
                        self.backbone_view_loss_layers
                    )
                elif self.use_backbone_view_loss:
                    if self.use_transition_view_boundary_selection:
                        self.adaptive_view_layer_selector.update(
                            intermediate_clses, labels, spectral_ids, view_ids
                        )
                        selector_stats = self.adaptive_view_layer_selector.stats()
                        if selector_stats['selector_weights_frozen']:
                            selected_position = int(
                                self.adaptive_view_layer_selector.selected_index.item()
                            )
                            if self.use_transition_view_tail_supervision:
                                tail_positions = tuple(
                                    range(selected_position + 1, len(intermediate_clses))
                                )
                                if not tail_positions:
                                    raise RuntimeError(
                                        'transition boundary has no later layer for '
                                        'tail supervision'
                                    )
                                layer_losses = []
                                layer_stats = []
                                for position in tail_positions:
                                    layer_losses.append(self.backbone_view_loss(
                                        intermediate_clses[position],
                                        labels,
                                        spectral_ids,
                                        view_ids,
                                    ))
                                    layer_stats.append(dict(
                                        self.backbone_view_loss.last_stats
                                    ))
                                self.last_backbone_view_loss = (
                                    torch.stack(layer_losses).mean()
                                )
                                self.last_backbone_view_stats = {
                                    key: sum(
                                        stats[key] for stats in layer_stats
                                    ) / len(layer_stats)
                                    for key in (
                                        'prototype_pairs', 'active_modalities',
                                        'positive_similarity', 'negative_similarity'
                                    )
                                }
                                self.last_backbone_view_stats['layers'] = tuple(
                                    self.backbone_view_loss_layers[position]
                                    for position in tail_positions
                                )
                                self.last_backbone_view_stats['per_layer_loss'] = tuple(
                                    stats['loss'] for stats in layer_stats
                                )
                                self.last_backbone_view_stats[
                                    'transition_boundary_layer'
                                ] = self.backbone_view_loss_layers[selected_position]
                            else:
                                self.last_backbone_view_loss = self.backbone_view_loss(
                                    intermediate_clses[selected_position],
                                    labels,
                                    spectral_ids,
                                    view_ids,
                                )
                                self.last_backbone_view_stats = dict(
                                    self.backbone_view_loss.last_stats
                                )
                                self.last_backbone_view_stats['layers'] = (
                                    self.backbone_view_loss_layers[selected_position],
                                )
                        else:
                            self.last_backbone_view_loss = (
                                intermediate_clses[0].sum() * 0.0
                            )
                            self.last_backbone_view_stats = {
                                'loss': 0.0,
                                'prototype_pairs': 0,
                                'active_modalities': 0,
                                'positive_similarity': 0.0,
                                'negative_similarity': 0.0,
                                'layers': (),
                            }
                        self.last_backbone_view_stats.update(selector_stats)
                    elif self.use_soft_view_layer_weighting:
                        self.adaptive_view_layer_selector.update(
                            intermediate_clses, labels, spectral_ids, view_ids
                        )
                        layer_losses = []
                        layer_stats = []
                        for intermediate_cls in intermediate_clses:
                            layer_losses.append(self.backbone_view_loss(
                                intermediate_cls, labels, spectral_ids, view_ids
                            ))
                            layer_stats.append(dict(self.backbone_view_loss.last_stats))
                        layer_losses = torch.stack(layer_losses)
                        layer_weights = self.adaptive_view_layer_selector.soft_weights.to(
                            device=layer_losses.device, dtype=layer_losses.dtype
                        )
                        self.last_backbone_view_loss = (
                            layer_losses * layer_weights
                        ).sum()
                        self.last_backbone_view_stats = {
                            key: sum(
                                float(layer_weights[index].detach()) * stats[key]
                                for index, stats in enumerate(layer_stats)
                            )
                            for key in (
                                'prototype_pairs', 'active_modalities',
                                'positive_similarity', 'negative_similarity'
                            )
                        }
                        self.last_backbone_view_stats.update(
                            self.adaptive_view_layer_selector.stats()
                        )
                        self.last_backbone_view_stats['layers'] = (
                            self.backbone_view_loss_layers
                        )
                        self.last_backbone_view_stats['per_layer_loss'] = tuple(
                            stats['loss'] for stats in layer_stats
                        )
                    elif self.use_adaptive_view_layer_selection:
                        self.adaptive_view_layer_selector.update(
                            intermediate_clses, labels, spectral_ids, view_ids
                        )
                        selected_position = int(
                            self.adaptive_view_layer_selector.selected_index.item()
                        )
                        self.last_backbone_view_loss = self.backbone_view_loss(
                            intermediate_clses[selected_position],
                            labels,
                            spectral_ids,
                            view_ids,
                        )
                        self.last_backbone_view_stats = dict(
                            self.backbone_view_loss.last_stats
                        )
                        self.last_backbone_view_stats.update(
                            self.adaptive_view_layer_selector.stats()
                        )
                        self.last_backbone_view_stats['layers'] = (
                            self.backbone_view_loss_layers[selected_position],
                        )
                    else:
                        layer_losses = []
                        layer_stats = []
                        for intermediate_cls in intermediate_clses:
                            layer_losses.append(self.backbone_view_loss(
                                intermediate_cls, labels, spectral_ids, view_ids
                            ))
                            layer_stats.append(dict(self.backbone_view_loss.last_stats))
                        self.last_backbone_view_loss = torch.stack(layer_losses).mean()
                        self.last_backbone_view_stats = {
                            key: sum(stats[key] for stats in layer_stats) / len(layer_stats)
                            for key in ('prototype_pairs', 'active_modalities',
                                        'positive_similarity', 'negative_similarity')
                        }
                        self.last_backbone_view_stats['layers'] = self.backbone_view_loss_layers
                        self.last_backbone_view_stats['per_layer_loss'] = tuple(
                            stats['loss'] for stats in layer_stats
                        )
                        self.last_backbone_view_stats.update(canonical_stats)
                if self.use_progressive_view_residual_transport:
                    transport = self.base.progressive_view_residual_transport
                    self.last_progressive_view_residual_transport_loss = (
                        self.progressive_view_residual_transport_loss(
                            transport.loss_native_residuals,
                            transport.loss_transported_residuals,
                            labels,
                            spectral_ids,
                            view_ids,
                        )
                    )
                    self.last_progressive_view_residual_transport_stats = dict(
                        self.base.last_progressive_view_residual_transport_stats
                    )
                    self.last_progressive_view_residual_transport_stats.update(
                        self.progressive_view_residual_transport_loss.last_stats
                    )
            else:
                global_feat = self.base(x, camera_ids, None, view_ids)
            if self.use_progressive_view_coordinate_attention:
                self.last_progressive_view_coordinate_loss = (
                    self.base.last_progressive_view_coordinate_loss
                )
                self.last_progressive_view_coordinate_stats = dict(
                    self.base.last_progressive_view_coordinate_stats
                )
            if self.training and self.use_cls_innovation_attention:
                prediction_loss = (
                    self.base.last_cls_innovation_prediction_loss
                )
                if prediction_loss is None:
                    raise RuntimeError(
                        'CLS innovation predictor loss was not produced'
                    )
                cross_view_loss, cross_view_stats = (
                    same_modality_cross_view_ranking_loss(
                        global_feat,
                        labels,
                        spectral_ids,
                        view_ids,
                        margin=self.cls_innovation_cross_view_margin,
                        temperature=self.cls_innovation_cross_view_temperature,
                    )
                )
                self.last_cls_innovation_attention_loss = (
                    prediction_loss
                    + float(cls_innovation_attention_scale) * cross_view_loss
                )
                self.last_cls_innovation_attention_stats = dict(
                    self.base.last_cls_innovation_attention_stats
                )
                self.last_cls_innovation_attention_stats.update(cross_view_stats)
                self.last_cls_innovation_attention_stats['total_loss'] = float(
                    self.last_cls_innovation_attention_loss.detach()
                )
            if self.use_patch_reliability:
                self.last_patch_reliability_stats.update(
                    self.base.last_patch_reliability_stats
                )
            if self.training and self.use_cross_view_relational_loss:
                self.last_cross_view_relational_loss = self.cross_view_relational_loss(
                    global_feat, labels, spectral_ids, view_ids
                )
                self.last_cross_view_relational_stats = dict(
                    self.cross_view_relational_loss.last_stats
                )
            if self.training and self.use_cfot:
                if not cfot_update_center_align:
                    self.last_cfot_center_batch = (
                        global_feat.detach(),
                        spectral_ids.detach(),
                        view_ids.detach(),
                    )
                global_feat, self.last_cfot_loss = self.cfot(
                    global_feat,
                    labels,
                    spectral_ids,
                    view_ids,
                    camera_ids=camera_ids,
                    ccpc_scale=cfot_ccpc_scale,
                    dccpc_scale=cfot_dccpc_scale,
                    smd_scale=cfot_smd_scale,
                    eigc_scale=cfot_eigc_scale,
                    update_center_align=cfot_update_center_align,
                )
                self.last_cfot_stats = self.cfot.last_stats
            if self.use_channel_reliability:
                if final_patch_tokens is None:
                    raise RuntimeError(
                        'channel reliability requires final patch tokens'
                    )
                (
                    global_feat,
                    self.last_channel_reliability_loss,
                    self.last_channel_reliability_stats,
                ) = self._apply_channel_reliability(
                    global_feat,
                    final_patch_tokens,
                    labels,
                    spectral_ids,
                    view_ids,
                    channel_reliability_scale,
                )
            if self.training and self.use_raw_token_partial_transport:
                self.last_raw_token_partial_loss = self.raw_token_partial_loss(
                    final_patch_tokens,
                    global_feat,
                    labels,
                    spectral_ids,
                    view_ids,
                )
                self.last_raw_token_partial_stats = dict(
                    self.raw_token_partial_loss.last_stats
                )
            feat = self.bottleneck(global_feat)
            cls_score = self.classifier(feat)
            if return_cfot_loss:
                return (
                    cls_score,
                    global_feat,
                    feat,
                    fcrl_loss,
                    self.last_cfot_loss,
                    self.last_patch_reliability_loss,
                    self.base.last_patch_view_router_loss,
                    self.last_cls_innovation_attention_loss,
                    self.last_channel_reliability_loss,
                    self.last_view_orthogonal_token_loss,
                    self.last_cross_view_evidence_token_loss,
                )
            return cls_score, global_feat, feat, fcrl_loss
        else:
            if self.use_cross_view_evidence_token:
                global_feat, _ = (
                    self.base.forward_with_cross_view_evidence_token(x, camids)
                )
                self.last_cross_view_evidence_token_stats = dict(
                    self.base.last_cross_view_evidence_token_stats
                )
            elif self.use_view_orthogonal_token:
                global_feat, _, _ = self.base.forward_with_view_orthogonal_token(
                    x, camids
                )
                self.last_view_orthogonal_token_stats = dict(
                    self.base.last_view_orthogonal_token_stats
                )
            elif self.use_channel_reliability:
                if camids is None:
                    raise ValueError('channel reliability inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                spectral_ids = torch.full(
                    (x.size(0),),
                    mode - 1,
                    dtype=torch.long,
                    device=x.device,
                )
                global_feat, final_patch_tokens = (
                    self.base.forward_with_final_tokens(x, camids)
                )
                global_feat = self.cfot.to_retrieval_space(
                    global_feat, spectral_ids, view_ids
                )
                global_feat, _, self.last_channel_reliability_stats = (
                    self._apply_channel_reliability(
                        global_feat,
                        final_patch_tokens,
                        torch.zeros_like(spectral_ids),
                        spectral_ids,
                        view_ids,
                        1.0,
                    )
                )
            elif self.use_progressive_view_coordinate_attention:
                if camids is None:
                    raise ValueError('PVCA inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                self.base.progressive_view_coordinate_attention_scale = 1.0
                global_feat = self.base(x, camids, None, view_ids)
            elif self.use_progressive_view_residual_transport:
                if camids is None:
                    raise ValueError('PVROT inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                self.base.progressive_view_residual_transport_scale = 1.0
                global_feat = self.base(x, camids, None, view_ids)
            elif self.use_patch_view_router:
                if camids is None:
                    raise ValueError('patch-view routing inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                self.base.patch_view_router_scale = 1.0
                global_feat = self.base(x, camids, None, view_ids)
            elif self.use_view_cls_query_routing:
                if camids is None:
                    raise ValueError('view CLS-query routing inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                global_feat = self.base.forward_with_view_cls_query_routing(
                    x, view_ids, camids
                )
            elif self.use_progressive_view_sidecar:
                if camids is None:
                    raise ValueError('progressive view sidecar inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                global_feat, _ = self.base.forward_with_progressive_view_sidecar(
                    x, view_ids, camids
                )
            elif self.use_view_canonical_pooling:
                if camids is None:
                    raise ValueError(
                        'view canonical pooling inference requires camera ids'
                    )
                view_ids = camids.to(x.device).ge(5).long()
                global_feat, _ = self.base.forward_with_view_canonical_pooling(
                    x, view_ids, camids
                )
            elif self.use_view_token_adapter or self.use_camera_token_transport:
                if camids is None:
                    raise ValueError('view-aware inference requires camera ids')
                view_ids = camids.to(x.device).ge(5).long()
                global_feat, _ = self.base.forward_with_view_adapter(
                    x, view_ids, camera_ids=camids
                )
            else:
                global_feat = self.base(x)
            if self.use_cfot and not self.use_channel_reliability:
                if camids is None:
                    raise ValueError('CFOT inference requires camera ids')
                spectral_ids = torch.full(
                    (global_feat.size(0),),
                    mode - 1,
                    dtype=torch.long,
                    device=global_feat.device,
                )
                view_ids = camids.to(global_feat.device).ge(5).long()
                global_feat = self.cfot.to_retrieval_space(
                    global_feat,
                    spectral_ids,
                    view_ids,
                )
            feat = self.bottleneck(global_feat)
            if self.neck_feat == 'after':
                return feat
            else:
                return global_feat

    def start_backbone_view_epoch(self, epoch):
        if self.use_backbone_view_loss and (
            self.use_adaptive_view_layer_selection
            or self.use_soft_view_layer_weighting
            or self.use_transition_view_boundary_selection
        ):
            self.adaptive_view_layer_selector.start_epoch(epoch)

    def finish_backbone_view_epoch(self, epoch):
        if self.use_backbone_view_loss and self.use_transition_view_boundary_selection:
            return self.adaptive_view_layer_selector.finish_epoch(epoch)
        return None

    @torch.no_grad()
    def update_cfot_center_alignment(self, center_batches):
        if not self.use_cfot or not center_batches:
            return
        features, spectral_ids, view_ids = zip(*center_batches)
        self.cfot.update_center_alignment(
            torch.cat(features, dim=0),
            torch.cat(spectral_ids, dim=0),
            torch.cat(view_ids, dim=0),
        )


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            if 'classifier' in i:
                continue
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


__factory_T_type = {
    'vit_base_in': vit_base_in,
    'vit_ics_lup': vit_ics_lup,
}

def make_model(cfg, num_class, camera_num, view_num):
    model = build_transformer(num_class, camera_num, view_num, cfg, __factory_T_type)
    print('===========building transformer===========')
    return model
