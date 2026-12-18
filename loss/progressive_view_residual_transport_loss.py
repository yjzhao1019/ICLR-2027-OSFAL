"""Cross-view supervision for progressive orthogonal CLS-residual transport."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProgressiveViewResidualTransportLoss(nn.Module):
    """Align same-ID Ground/Aerial residual prototypes without using negatives.

    The residual tensors used by this loss are produced from detached native
    block increments.  Consequently, this objective trains only the orthogonal
    transport while the ordinary ReID objectives remain responsible for the
    backbone and for the transported main feature path.
    """

    def __init__(self):
        super().__init__()
        self.last_stats = {}

    @staticmethod
    def _paired_cosines(features, labels, spectral_ids, view_ids):
        similarities = []
        prototype_pairs = 0
        active_modalities = 0

        normalized = F.normalize(features.float(), dim=1, eps=1e-6)
        for spectral_id in spectral_ids.unique(sorted=True):
            spectral_mask = spectral_ids == spectral_id
            modality_labels = labels[spectral_mask]
            modality_features = normalized[spectral_mask]
            modality_views = view_ids[spectral_mask]
            modality_pairs = []

            for identity in modality_labels.unique(sorted=True):
                identity_mask = modality_labels == identity
                ground = modality_features[
                    identity_mask & (modality_views == 0)
                ]
                aerial = modality_features[
                    identity_mask & (modality_views == 1)
                ]
                if ground.numel() == 0 or aerial.numel() == 0:
                    continue
                ground_proto = F.normalize(ground.mean(dim=0), dim=0, eps=1e-6)
                aerial_proto = F.normalize(aerial.mean(dim=0), dim=0, eps=1e-6)
                modality_pairs.append((ground_proto * aerial_proto).sum())

            if modality_pairs:
                similarities.extend(modality_pairs)
                prototype_pairs += len(modality_pairs)
                active_modalities += 1

        if not similarities:
            return features.sum() * 0.0, 0, 0
        return torch.stack(similarities), prototype_pairs, active_modalities

    def forward(
        self,
        native_residuals,
        transported_residuals,
        labels,
        spectral_ids,
        view_ids,
    ):
        if len(native_residuals) != len(transported_residuals):
            raise ValueError('native and transported residual counts must match')
        if not native_residuals:
            raise ValueError('progressive residual transport needs at least one layer')

        layer_losses = []
        native_means = []
        transported_means = []
        layer_pairs = []
        active_modalities = []

        for native, transported in zip(native_residuals, transported_residuals):
            native_cosines, native_pairs, native_modalities = self._paired_cosines(
                native, labels, spectral_ids, view_ids
            )
            transported_cosines, transported_pairs, transported_modalities = (
                self._paired_cosines(
                    transported, labels, spectral_ids, view_ids
                )
            )
            if native_pairs != transported_pairs:
                raise RuntimeError('paired prototype counts changed after transport')
            if transported_pairs == 0:
                continue
            layer_losses.append(1.0 - transported_cosines.mean())
            native_means.append(native_cosines.mean().detach())
            transported_means.append(transported_cosines.mean().detach())
            layer_pairs.append(transported_pairs)
            active_modalities.append(transported_modalities)

        zero = transported_residuals[0].sum() * 0.0
        loss = torch.stack(layer_losses).mean() if layer_losses else zero
        native_mean = (
            torch.stack(native_means).mean() if native_means else zero.detach()
        )
        transported_mean = (
            torch.stack(transported_means).mean()
            if transported_means
            else zero.detach()
        )
        self.last_stats = {
            'loss': float(loss.detach()),
            'prototype_pairs': int(sum(layer_pairs)),
            'active_modalities': float(
                sum(active_modalities) / max(len(active_modalities), 1)
            ),
            'native_similarity': float(native_mean),
            'transported_similarity': float(transported_mean),
            'similarity_gain': float(transported_mean - native_mean),
            'per_layer_native_similarity': tuple(
                float(value) for value in native_means
            ),
            'per_layer_transported_similarity': tuple(
                float(value) for value in transported_means
            ),
            'per_layer_pairs': tuple(int(value) for value in layer_pairs),
        }
        return loss
