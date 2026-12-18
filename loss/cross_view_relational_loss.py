"""Backbone-agnostic modality-conditioned cross-view relation calibration."""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class CrossViewRelationalLoss(nn.Module):
    """Match reliable Ground/Aerial ID neighbourhoods within each modality.

    The module keeps detached EMA prototypes for every (spectral, view, ID)
    domain cell. For a current identity that appears in both views, a Ground
    prototype teaches the *relative* identity neighbourhood of its Aerial
    counterpart and vice versa. The loss never directly pulls their feature
    vectors together and is independent of a backbone layer index.
    """

    def __init__(
        self,
        num_classes,
        feature_dim,
        num_spectral=3,
        momentum=0.2,
        temperature=0.10,
        topk=32,
        confidence_margin=0.05,
        hardness_temperature=0.10,
    ):
        super().__init__()
        if not 0 < momentum <= 1:
            raise ValueError('momentum must be in (0, 1]')
        if temperature <= 0 or hardness_temperature <= 0:
            raise ValueError('temperatures must be positive')
        if topk < 1:
            raise ValueError('topk must be positive')
        self.num_classes = int(num_classes)
        self.num_spectral = int(num_spectral)
        self.momentum = float(momentum)
        self.temperature = float(temperature)
        self.topk = int(topk)
        self.confidence_margin = float(confidence_margin)
        self.hardness_temperature = float(hardness_temperature)
        self.register_buffer(
            'prototypes', torch.zeros(num_spectral, 2, num_classes, feature_dim)
        )
        self.register_buffer(
            'prototype_valid', torch.zeros(num_spectral, 2, num_classes, dtype=torch.bool)
        )
        self.last_stats = {}

    @staticmethod
    def _group_prototypes(features, labels, spectral_ids, view_ids):
        """Return normalized local means keyed by spectral, view and identity."""
        features = F.normalize(features.float(), dim=1)
        keys = torch.stack((spectral_ids.long(), view_ids.long(), labels.long()), dim=1)
        unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
        sums = features.new_zeros((unique_keys.size(0), features.size(1)))
        counts = features.new_zeros(unique_keys.size(0))
        sums.index_add_(0, inverse, features)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype))
        return unique_keys, F.normalize(sums / counts.unsqueeze(1).clamp_min(1.0), dim=1)

    @torch.no_grad()
    def _update_memory(self, keys, values):
        """All ranks apply the same EMA update without all-reducing dense banks."""
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            local_count = torch.tensor([keys.size(0)], device=keys.device, dtype=torch.long)
            counts = [torch.zeros_like(local_count) for _ in range(world_size)]
            dist.all_gather(counts, local_count)
            max_count = max(int(count.item()) for count in counts)
            if max_count == 0:
                return
            padded_keys = torch.full((max_count, 3), -1, device=keys.device, dtype=torch.long)
            padded_values = values.new_zeros((max_count, values.size(1)))
            padded_keys[:keys.size(0)] = keys
            padded_values[:values.size(0)] = values
            gathered_keys = [torch.empty_like(padded_keys) for _ in range(world_size)]
            gathered_values = [torch.empty_like(padded_values) for _ in range(world_size)]
            dist.all_gather(gathered_keys, padded_keys)
            dist.all_gather(gathered_values, padded_values)
            keys = torch.cat(
                [item[:int(count.item())] for item, count in zip(gathered_keys, counts)], dim=0
            )
            values = torch.cat(
                [item[:int(count.item())] for item, count in zip(gathered_values, counts)], dim=0
            )
        if keys.numel() == 0:
            return
        flat_ids = (
            keys[:, 0] * (2 * self.num_classes)
            + keys[:, 1] * self.num_classes
            + keys[:, 2]
        )
        unique_ids, inverse = torch.unique(flat_ids, return_inverse=True)
        mean_values = values.new_zeros((unique_ids.size(0), values.size(1)))
        counts = values.new_zeros(unique_ids.size(0))
        mean_values.index_add_(0, inverse, values)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=values.dtype))
        mean_values = F.normalize(mean_values / counts.unsqueeze(1).clamp_min(1.0), dim=1)
        spectral = unique_ids // (2 * self.num_classes)
        residual = unique_ids % (2 * self.num_classes)
        view = residual // self.num_classes
        identity = residual % self.num_classes
        old = self.prototypes[spectral, view, identity]
        updated = F.normalize((1.0 - self.momentum) * old + self.momentum * mean_values, dim=1)
        self.prototypes[spectral, view, identity] = updated
        self.prototype_valid[spectral, view, identity] = True

    def _directional_relation(self, student, teacher, student_bank, teacher_bank, candidate_ids, identity):
        teacher_scores = (teacher.detach() @ teacher_bank.t()) / self.temperature
        student_scores = (student @ student_bank.t()) / self.temperature
        available = candidate_ids.ne(identity)
        if int(available.sum()) < 2:
            return None
        teacher_scores = teacher_scores[available]
        student_scores = student_scores[available]
        neighbour_count = min(self.topk, teacher_scores.numel())
        selected = teacher_scores.topk(neighbour_count, largest=True).indices
        target = F.softmax(teacher_scores[selected], dim=0)
        return F.kl_div(F.log_softmax(student_scores[selected], dim=0), target, reduction='sum')

    def forward(self, features, labels, spectral_ids, view_ids):
        zero = features.sum() * 0.0
        keys, values = self._group_prototypes(features, labels, spectral_ids, view_ids)
        losses = []
        weights = []
        positive_similarities = []
        hard_negative_similarities = []
        reliable_pairs = 0
        participating_pairs = 0
        active_modalities = 0

        memory = F.normalize(self.prototypes.detach().float(), dim=-1)
        valid_memory = self.prototype_valid.detach()
        for spectral in range(self.num_spectral):
            spectral_keys = keys[:, 0].eq(spectral)
            local_ids = keys[spectral_keys, 2].unique(sorted=True)
            pairs_in_modality = 0
            for identity_tensor in local_ids:
                identity = int(identity_tensor.item())
                ground_match = spectral_keys & keys[:, 1].eq(0) & keys[:, 2].eq(identity)
                aerial_match = spectral_keys & keys[:, 1].eq(1) & keys[:, 2].eq(identity)
                if not ground_match.any() or not aerial_match.any():
                    continue
                candidates = valid_memory[spectral, 0] & valid_memory[spectral, 1]
                candidates[identity] = False
                if int(candidates.sum()) < 2:
                    continue
                ground = values[ground_match][0]
                aerial = values[aerial_match][0]
                ground_bank = memory[spectral, 0, candidates]
                aerial_bank = memory[spectral, 1, candidates]
                candidate_ids = torch.arange(self.num_classes, device=features.device)[candidates]
                positive = ground @ aerial
                hard_ground = (ground.detach() @ aerial_bank.t()).max()
                hard_aerial = (aerial.detach() @ ground_bank.t()).max()
                confidence = positive.detach() - torch.maximum(hard_ground, hard_aerial)
                relation_ga = self._directional_relation(
                    aerial, ground, aerial_bank, ground_bank, candidate_ids, identity
                )
                relation_ag = self._directional_relation(
                    ground, aerial, ground_bank, aerial_bank, candidate_ids, identity
                )
                if relation_ga is None or relation_ag is None:
                    continue
                hardness = torch.maximum(hard_ground, hard_aerial) - positive.detach()
                reliability = torch.sigmoid(
                    (confidence - self.confidence_margin) / self.hardness_temperature
                ).detach()
                hardness_weight = torch.sigmoid(
                    hardness / self.hardness_temperature
                ).detach()
                weight = reliability * hardness_weight
                losses.append(weight * 0.5 * (relation_ga + relation_ag))
                weights.append(weight)
                positive_similarities.append(positive.detach())
                hard_negative_similarities.append(torch.maximum(hard_ground, hard_aerial))
                reliable_pairs += int(float(confidence) >= self.confidence_margin)
                participating_pairs += 1
                pairs_in_modality += 1
            if pairs_in_modality:
                active_modalities += 1

        loss = torch.stack(losses).mean() if losses else zero
        self._update_memory(keys.detach(), values.detach())
        self.last_stats = {
            'loss': float(loss.detach()),
            'reliable_pairs': reliable_pairs,
            'participating_pairs': participating_pairs,
            'active_modalities': active_modalities,
            'mean_weight': float(torch.stack(weights).mean()) if weights else 0.0,
            'positive_similarity': float(torch.stack(positive_similarities).mean()) if positive_similarities else 0.0,
            'hard_negative_similarity': float(torch.stack(hard_negative_similarities).mean()) if hard_negative_similarities else 0.0,
            'memory_cells': int(self.prototype_valid.sum()),
        }
        return loss
