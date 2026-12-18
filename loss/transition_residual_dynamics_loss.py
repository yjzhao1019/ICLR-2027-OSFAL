"""Identity-preserving cross-view supervision for one Transformer transition."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransitionResidualDynamicsLoss(nn.Module):
    """Make the first post-boundary CLS residual cancel the existing view gap."""

    def __init__(self, preserve_weight=1.0):
        super().__init__()
        if preserve_weight < 0.0:
            raise ValueError('preserve_weight must be nonnegative')
        self.preserve_weight = float(preserve_weight)
        self.last_stats = {}

    @staticmethod
    def _off_diagonal_mse(current, target):
        if current.size(0) < 2:
            return current.sum() * 0.0
        mask = ~torch.eye(
            current.size(0), dtype=torch.bool, device=current.device
        )
        return F.mse_loss(current[mask], target[mask])

    def forward(self, before, after, labels, spectral_ids, view_ids):
        zero = after.sum() * 0.0
        repair_losses = []
        preserve_losses = []
        before_cosines = []
        after_cosines = []
        update_antialignments = []
        prototype_pairs = 0
        active_modalities = 0

        for spectral_id in spectral_ids.unique(sorted=True):
            spectral_mask = spectral_ids == spectral_id
            modality_labels = labels[spectral_mask]
            modality_views = view_ids[spectral_mask]
            modality_before = before[spectral_mask].float()
            modality_after = after[spectral_mask].float()
            before_ground = []
            before_aerial = []
            after_ground = []
            after_aerial = []

            for identity in modality_labels.unique(sorted=True):
                identity_mask = modality_labels == identity
                ground_mask = identity_mask & (modality_views == 0)
                aerial_mask = identity_mask & (modality_views == 1)
                if not ground_mask.any() or not aerial_mask.any():
                    continue
                before_ground.append(modality_before[ground_mask].mean(dim=0))
                before_aerial.append(modality_before[aerial_mask].mean(dim=0))
                after_ground.append(modality_after[ground_mask].mean(dim=0))
                after_aerial.append(modality_after[aerial_mask].mean(dim=0))

            if len(before_ground) < 2:
                continue

            bg = F.normalize(torch.stack(before_ground), dim=1)
            ba = F.normalize(torch.stack(before_aerial), dim=1)
            ag = F.normalize(torch.stack(after_ground), dim=1)
            aa = F.normalize(torch.stack(after_aerial), dim=1)

            gap_before = bg - ba
            transition_update = (ag - bg.detach()) - (aa - ba.detach())
            repair = 1.0 - F.cosine_similarity(
                transition_update,
                -gap_before.detach(),
                dim=1,
                eps=1e-6,
            ).mean()
            repair_losses.append(repair)

            preserve = 0.5 * (
                self._off_diagonal_mse(
                    ag @ ag.t(), (bg @ bg.t()).detach()
                )
                + self._off_diagonal_mse(
                    aa @ aa.t(), (ba @ ba.t()).detach()
                )
            )
            preserve_losses.append(preserve)
            before_cosines.append((bg * ba).sum(dim=1).mean())
            after_cosines.append((ag * aa).sum(dim=1).mean())
            update_antialignments.append(1.0 - repair.detach())
            prototype_pairs += len(before_ground)
            active_modalities += 1

        repair_loss = torch.stack(repair_losses).mean() if repair_losses else zero
        preserve_loss = (
            torch.stack(preserve_losses).mean() if preserve_losses else zero
        )
        loss = repair_loss + self.preserve_weight * preserve_loss
        before_similarity = (
            torch.stack(before_cosines).mean() if before_cosines else zero.detach()
        )
        after_similarity = (
            torch.stack(after_cosines).mean() if after_cosines else zero.detach()
        )
        self.last_stats = {
            'loss': float(loss.detach()),
            'repair_loss': float(repair_loss.detach()),
            'preserve_loss': float(preserve_loss.detach()),
            'prototype_pairs': prototype_pairs,
            'active_modalities': active_modalities,
            # Compatibility with the existing BVL metrics logger.
            'positive_similarity': float(after_similarity.detach()),
            'negative_similarity': float(before_similarity.detach()),
            'before_cross_view_similarity': float(before_similarity.detach()),
            'after_cross_view_similarity': float(after_similarity.detach()),
            'cross_view_similarity_gain': float(
                (after_similarity - before_similarity).detach()
            ),
            'update_gap_antialignment': float(
                torch.stack(update_antialignments).mean()
                if update_antialignments
                else 0.0
            ),
        }
        return loss
