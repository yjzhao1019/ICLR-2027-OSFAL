"""Cross-view identity supervision over all final-layer ViT patch tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RawTokenPartialTransportLoss(nn.Module):
    """Rank reliable cross-view positives ahead of hard cross-view negatives.

    Pair mining uses the detached global feature.  Every selected image pair is
    compared with all patch tokens through dustbin-augmented entropic OT.  The
    transport plan is solved without autograd and used as an envelope-gradient
    weight on the differentiable token cost.
    """

    def __init__(
        self,
        margin=0.20,
        temperature=0.10,
        dustbin_mass=0.35,
        dustbin_cost=0.35,
        sinkhorn_epsilon=0.07,
        sinkhorn_iterations=20,
        cls_distill_weight=0.0,
        cls_distill_temperature=0.10,
        cls_distill_min_margin=0.0,
    ):
        super().__init__()
        if temperature <= 0 or sinkhorn_epsilon <= 0:
            raise ValueError('temperature and Sinkhorn epsilon must be positive')
        if not 0.0 < dustbin_mass < 0.5:
            raise ValueError('dustbin mass must lie in (0, 0.5)')
        if sinkhorn_iterations < 1:
            raise ValueError('Sinkhorn iterations must be positive')
        if cls_distill_weight < 0:
            raise ValueError('CLS distillation weight must be nonnegative')
        if cls_distill_temperature <= 0:
            raise ValueError('CLS distillation temperature must be positive')
        self.margin = float(margin)
        self.temperature = float(temperature)
        self.dustbin_mass = float(dustbin_mass)
        self.dustbin_cost = float(dustbin_cost)
        self.sinkhorn_epsilon = float(sinkhorn_epsilon)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.cls_distill_weight = float(cls_distill_weight)
        self.cls_distill_temperature = float(cls_distill_temperature)
        self.cls_distill_min_margin = float(cls_distill_min_margin)
        self.last_stats = {}

    def _partial_distance(self, source, target):
        source = F.normalize(source.float(), dim=-1)
        target = F.normalize(target.float(), dim=-1)
        real_cost = (1.0 - torch.bmm(source, target.transpose(1, 2))).clamp(0.0, 2.0)
        pairs, patches, _ = real_cost.shape
        augmented = real_cost.new_full(
            (pairs, patches + 1, patches + 1), self.dustbin_cost
        )
        augmented[:, :patches, :patches] = real_cost
        augmented[:, patches, patches] = 0.0
        real_mass = (1.0 - self.dustbin_mass) / float(patches)
        marginal = real_cost.new_full((pairs, patches + 1), real_mass)
        marginal[:, patches] = self.dustbin_mass

        # Danskin/envelope gradient: the optimal plan weights d(cost)/d(tokens),
        # while gradients through the iterative solver are unnecessary.
        with torch.no_grad():
            detached_cost = augmented.detach()
            log_kernel = -detached_cost / self.sinkhorn_epsilon
            log_marginal = marginal.log()
            log_u = torch.zeros_like(log_marginal)
            log_v = torch.zeros_like(log_marginal)
            for _ in range(self.sinkhorn_iterations):
                log_u = log_marginal - torch.logsumexp(
                    log_kernel + log_v.unsqueeze(1), dim=2
                )
                log_v = log_marginal - torch.logsumexp(
                    log_kernel + log_u.unsqueeze(2), dim=1
                )
            plan = torch.exp(log_kernel + log_u.unsqueeze(2) + log_v.unsqueeze(1))
        return (plan * augmented).sum(dim=(1, 2))

    def forward(self, tokens, global_features, labels, spectral_ids, view_ids):
        if tokens.ndim != 3:
            raise ValueError('tokens must have shape [samples, patches, channels]')
        zero = tokens.sum() * 0.0
        normalized_global = F.normalize(global_features.detach().float(), dim=-1)
        global_distance = 1.0 - normalized_global @ normalized_global.t()
        same_spectral = spectral_ids[:, None].eq(spectral_ids[None, :])
        cross_view = view_ids[:, None].ne(view_ids[None, :])
        same_identity = labels[:, None].eq(labels[None, :])
        positive = same_identity & same_spectral & cross_view
        negative = (~same_identity) & same_spectral & cross_view
        valid = positive.any(dim=1) & negative.any(dim=1)
        anchors = valid.nonzero(as_tuple=False).flatten()
        if anchors.numel() == 0:
            self.last_stats = {
                'loss': 0.0,
                'anchors': 0,
                'positive_distance': 0.0,
                'negative_distance': 0.0,
                'margin': 0.0,
                'patches': int(tokens.size(1)),
                'token_loss': 0.0,
                'cls_distill_loss': 0.0,
                'cls_margin': 0.0,
                'teacher_confidence': 0.0,
                'reliable_fraction': 0.0,
            }
            return zero

        # The closest same-ID pair is the visibility-reliable positive; the
        # closest different-ID pair is the currently most confusing negative.
        positive_index = global_distance.masked_fill(~positive, float('inf')).argmin(dim=1)
        negative_index = global_distance.masked_fill(~negative, float('inf')).argmin(dim=1)
        anchor_tokens = tokens.index_select(0, anchors)
        positive_tokens = tokens.index_select(0, positive_index.index_select(0, anchors))
        negative_tokens = tokens.index_select(0, negative_index.index_select(0, anchors))
        positive_distance = self._partial_distance(anchor_tokens, positive_tokens)
        negative_distance = self._partial_distance(anchor_tokens, negative_tokens)
        raw_margin = negative_distance - positive_distance
        token_loss = self.temperature * F.softplus(
            (self.margin - raw_margin) / self.temperature
        ).mean()

        # The partial-OT branch is a training-only teacher.  It must not receive
        # gradients from CLS distillation: only the ordinary CLS descriptor is
        # asked to reproduce reliable cross-view token ordering.  A one-sided
        # target avoids shrinking an already-better CLS margin.
        anchor_global = F.normalize(
            global_features.index_select(0, anchors).float(), dim=-1
        )
        positive_global = F.normalize(
            global_features.index_select(
                0, positive_index.index_select(0, anchors)
            ).float(),
            dim=-1,
        )
        negative_global = F.normalize(
            global_features.index_select(
                0, negative_index.index_select(0, anchors)
            ).float(),
            dim=-1,
        )
        cls_positive_distance = 1.0 - (anchor_global * positive_global).sum(dim=1)
        cls_negative_distance = 1.0 - (anchor_global * negative_global).sum(dim=1)
        cls_margin = cls_negative_distance - cls_positive_distance
        teacher_margin = raw_margin.detach()
        reliable_excess = (
            teacher_margin - self.cls_distill_min_margin
        ).clamp_min(0.0)
        teacher_confidence = torch.tanh(
            reliable_excess / self.cls_distill_temperature
        )
        distill_per_anchor = self.cls_distill_temperature * F.softplus(
            (teacher_margin - cls_margin) / self.cls_distill_temperature
        )
        confidence_sum = teacher_confidence.sum()
        cls_distill_loss = (
            (teacher_confidence * distill_per_anchor).sum()
            / confidence_sum.clamp_min(1.0)
        )
        loss = token_loss + self.cls_distill_weight * cls_distill_loss
        self.last_stats = {
            'loss': float(loss.detach()),
            'token_loss': float(token_loss.detach()),
            'cls_distill_loss': float(cls_distill_loss.detach()),
            'anchors': int(anchors.numel()),
            'positive_distance': float(positive_distance.mean().detach()),
            'negative_distance': float(negative_distance.mean().detach()),
            'margin': float(raw_margin.mean().detach()),
            'cls_margin': float(cls_margin.mean().detach()),
            'teacher_confidence': float(teacher_confidence.mean().detach()),
            'reliable_fraction': float(
                teacher_margin.gt(self.cls_distill_min_margin).float().mean()
            ),
            'patches': int(tokens.size(1)),
        }
        return loss
