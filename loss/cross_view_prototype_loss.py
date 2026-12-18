"""Local cross-view supervision for an intermediate ViT representation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossViewPrototypeLoss(nn.Module):
    """Contrast Ground/Aerial ID prototypes separately within each modality."""

    def __init__(self, temperature=0.20):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.last_stats = {}

    def forward(self, features, labels, spectral_ids, view_ids):
        zero = features.sum() * 0.0
        losses = []
        positive_similarities = []
        negative_similarities = []
        prototype_pairs = 0
        active_modalities = 0

        for spectral_id in spectral_ids.unique(sorted=True):
            spectral_mask = spectral_ids == spectral_id
            modality_labels = labels[spectral_mask]
            modality_features = F.normalize(features[spectral_mask].float(), dim=1)
            modality_views = view_ids[spectral_mask]
            ground_prototypes = []
            aerial_prototypes = []

            for identity in modality_labels.unique(sorted=True):
                identity_mask = modality_labels == identity
                ground = modality_features[identity_mask & (modality_views == 0)]
                aerial = modality_features[identity_mask & (modality_views == 1)]
                if ground.numel() == 0 or aerial.numel() == 0:
                    continue
                ground_prototypes.append(F.normalize(ground.mean(dim=0), dim=0))
                aerial_prototypes.append(F.normalize(aerial.mean(dim=0), dim=0))

            if len(ground_prototypes) < 2:
                continue

            ground = torch.stack(ground_prototypes)
            aerial = torch.stack(aerial_prototypes)
            logits = ground @ aerial.t() / self.temperature
            targets = torch.arange(logits.size(0), device=logits.device)
            losses.append(
                0.5
                * (
                    F.cross_entropy(logits, targets)
                    + F.cross_entropy(logits.t(), targets)
                )
            )

            similarities = ground @ aerial.t()
            positive_similarities.append(similarities.diagonal().mean())
            off_diagonal = similarities[
                ~torch.eye(
                    similarities.size(0), dtype=torch.bool, device=similarities.device
                )
            ]
            if off_diagonal.numel() > 0:
                negative_similarities.append(off_diagonal.mean())
            prototype_pairs += int(logits.size(0))
            active_modalities += 1

        loss = torch.stack(losses).mean() if losses else zero
        self.last_stats = {
            "loss": float(loss.detach()),
            "prototype_pairs": prototype_pairs,
            "active_modalities": active_modalities,
            "positive_similarity": (
                float(torch.stack(positive_similarities).mean().detach())
                if positive_similarities
                else 0.0
            ),
            "negative_similarity": (
                float(torch.stack(negative_similarities).mean().detach())
                if negative_similarities
                else 0.0
            ),
        }
        return loss
