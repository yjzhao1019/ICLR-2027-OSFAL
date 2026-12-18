"""Stop-gradient selection of a cross-view supervision layer."""

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveViewLayerSelector(nn.Module):
    """Select the identity-mature layer that retains correctable view gap.

    Selection statistics are computed under no-grad.  Only the BVL evaluated
    at the selected layer contributes gradients to the backbone.
    """

    def __init__(self, num_layers, momentum=0.99, soft_freeze_epoch=0):
        super().__init__()
        if int(num_layers) < 1:
            raise ValueError('num_layers must be positive')
        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError('selector momentum must be in [0, 1)')
        self.num_layers = int(num_layers)
        self.momentum = float(momentum)
        self.soft_freeze_epoch = int(soft_freeze_epoch)
        if self.soft_freeze_epoch < 0:
            raise ValueError('soft_freeze_epoch must be nonnegative')
        self.register_buffer('ema_utility', torch.zeros(self.num_layers))
        self.register_buffer('ema_reliability', torch.zeros(self.num_layers))
        self.register_buffer('ema_view_gap', torch.zeros(self.num_layers))
        self.register_buffer('last_utility', torch.zeros(self.num_layers))
        self.register_buffer('last_reliability', torch.zeros(self.num_layers))
        self.register_buffer('last_view_gap', torch.zeros(self.num_layers))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        self.register_buffer(
            'selected_index',
            torch.tensor(max(0, self.num_layers // 2), dtype=torch.long),
        )
        self.register_buffer(
            'soft_weights',
            torch.full((self.num_layers,), 1.0 / self.num_layers),
        )
        self.register_buffer('weights_frozen', torch.zeros((), dtype=torch.bool))
        self.register_buffer('weights_frozen_at_epoch', torch.zeros((), dtype=torch.long))
        self.current_epoch = 0

    @staticmethod
    def _layer_totals(features, labels, spectral_ids, view_ids):
        """Return sufficient statistics without creating a gradient path."""
        device = features.device
        totals = torch.zeros(6, device=device, dtype=torch.float64)
        normalized = F.normalize(features.detach().float(), dim=1)

        for spectral_id in spectral_ids.unique(sorted=True):
            spectral_mask = spectral_ids == spectral_id
            modality_features = normalized[spectral_mask]
            modality_labels = labels[spectral_mask]
            modality_views = view_ids[spectral_mask]
            ground_prototypes = []
            aerial_prototypes = []

            for identity in modality_labels.unique(sorted=True):
                identity_mask = modality_labels == identity
                ground = modality_features[identity_mask & modality_views.eq(0)]
                aerial = modality_features[identity_mask & modality_views.eq(1)]
                if ground.numel() > 0 and aerial.numel() > 0:
                    ground_prototypes.append(F.normalize(ground.mean(0), dim=0))
                    aerial_prototypes.append(F.normalize(aerial.mean(0), dim=0))

                # Mean off-diagonal similarity gives an independent same-view
                # coherence estimate whenever at least two samples are present.
                for same_view in (ground, aerial):
                    if same_view.size(0) < 2:
                        continue
                    similarity = same_view @ same_view.transpose(0, 1)
                    mask = ~torch.eye(
                        same_view.size(0), dtype=torch.bool, device=device
                    )
                    totals[4] += similarity[mask].mean().double()
                    totals[5] += 1.0

            if len(ground_prototypes) < 2:
                continue
            ground = torch.stack(ground_prototypes)
            aerial = torch.stack(aerial_prototypes)
            similarity = ground @ aerial.transpose(0, 1)
            positive = similarity.diagonal()
            off_diagonal = ~torch.eye(
                similarity.size(0), dtype=torch.bool, device=device
            )
            hard_ground = similarity.masked_fill(~off_diagonal, float('-inf')).max(1).values
            hard_aerial = similarity.masked_fill(~off_diagonal, float('-inf')).max(0).values
            totals[0] += (positive > hard_ground).sum().double()
            totals[0] += (positive > hard_aerial).sum().double()
            totals[1] += float(2 * positive.numel())
            totals[2] += positive.sum().double()
            totals[3] += float(positive.numel())
        return totals

    @torch.no_grad()
    def update(self, layer_features, labels, spectral_ids, view_ids):
        if len(layer_features) != self.num_layers:
            raise ValueError(
                'selector expected {} layers, got {}'.format(
                    self.num_layers, len(layer_features)
                )
            )
        if self.weights_frozen.item():
            return
        totals = torch.stack(
            [
                self._layer_totals(features, labels, spectral_ids, view_ids)
                for features in layer_features
            ]
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)

        reliability = totals[:, 0] / totals[:, 1].clamp_min(1.0)
        cross_view_similarity = totals[:, 2] / totals[:, 3].clamp_min(1.0)
        same_view_similarity = totals[:, 4] / totals[:, 5].clamp_min(1.0)
        view_gap = same_view_similarity - cross_view_similarity
        valid = totals[:, 1].gt(0) & totals[:, 3].gt(0) & totals[:, 5].gt(0)
        utility = reliability * view_gap.clamp_min(0.0)
        utility = torch.where(valid, utility, torch.zeros_like(utility))
        reliability = torch.where(valid, reliability, torch.zeros_like(reliability))
        view_gap = torch.where(valid, view_gap, torch.zeros_like(view_gap))

        utility = utility.to(self.ema_utility.dtype)
        reliability = reliability.to(self.ema_reliability.dtype)
        view_gap = view_gap.to(self.ema_view_gap.dtype)
        self.last_utility.copy_(utility)
        self.last_reliability.copy_(reliability)
        self.last_view_gap.copy_(view_gap)
        if self.num_updates.item() == 0:
            self.ema_utility.copy_(utility)
            self.ema_reliability.copy_(reliability)
            self.ema_view_gap.copy_(view_gap)
        else:
            keep = self.momentum
            self.ema_utility.mul_(keep).add_(utility, alpha=1.0 - keep)
            self.ema_reliability.mul_(keep).add_(reliability, alpha=1.0 - keep)
            self.ema_view_gap.mul_(keep).add_(view_gap, alpha=1.0 - keep)
        self.num_updates.add_(1)

    @torch.no_grad()
    def start_epoch(self, epoch):
        self.current_epoch = int(epoch)
        if self.num_updates.item() > 0:
            self.selected_index.copy_(self.ema_utility.argmax())
        if (
            self.soft_freeze_epoch > 0
            and self.current_epoch > self.soft_freeze_epoch
            and not self.weights_frozen.item()
        ):
            centered = self.ema_utility - self.ema_utility.mean()
            scale = centered.square().mean().sqrt().clamp_min(1e-6)
            self.soft_weights.copy_(torch.softmax(centered / scale, dim=0))
            self.selected_index.copy_(self.soft_weights.argmax())
            self.weights_frozen.fill_(True)
            self.weights_frozen_at_epoch.fill_(self.current_epoch)

    def stats(self):
        index = int(self.selected_index.item())
        return {
            'selected_layer': index + 1,
            'selector_utility': float(self.ema_utility[index]),
            'selector_reliability': float(self.ema_reliability[index]),
            'selector_view_gap': float(self.ema_view_gap[index]),
            'selector_updates': int(self.num_updates.item()),
            'selector_epoch': self.current_epoch,
            'selector_weights': tuple(float(value) for value in self.soft_weights),
            'selector_weight_max': float(self.soft_weights.max()),
            'selector_weight_entropy': float(
                -(
                    self.soft_weights
                    * self.soft_weights.clamp_min(1e-12).log()
                ).sum()
                / self.soft_weights.new_tensor(float(self.num_layers)).log()
            ) if self.num_layers > 1 else 0.0,
            'selector_weights_frozen': bool(self.weights_frozen.item()),
            'selector_weights_frozen_at_epoch': int(
                self.weights_frozen_at_epoch.item()
            ),
        }


class SemanticTransitionBoundarySelector(nn.Module):
    """Find the last view-sensitive layer before view/identity semantics cross.

    Normal training batches populate two occurrence-interleaved prototype slots
    for every identity, spectrum and view.  At epoch end the sufficient
    statistics are summed across DDP ranks and evaluated on fixed disjoint
    identity folds.  No selector statistic has a gradient path to the model.

    The large epoch-local bank deliberately is *not* a registered buffer: DDP
    would otherwise broadcast it before every forward and checkpoints would
    grow by hundreds of MiB.  Only the small decision state is persistent.
    """

    def __init__(
        self,
        num_layers,
        feature_dim,
        num_classes,
        num_modalities=3,
        folds=5,
        partition_seeds=(1234, 42, 2026),
        min_score_epoch=5,
        stability_epochs=3,
        deadline_epoch=30,
        macro_vote_fraction=0.80,
        modality_vote_fraction=2.0 / 3.0,
        modality_total_vote_fraction=0.80,
        dynamic_routing=False,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.num_modalities = int(num_modalities)
        self.folds = int(folds)
        self.partition_seeds = tuple(int(seed) for seed in partition_seeds)
        self.min_score_epoch = int(min_score_epoch)
        self.stability_epochs = int(stability_epochs)
        self.deadline_epoch = int(deadline_epoch)
        self.macro_vote_fraction = float(macro_vote_fraction)
        self.modality_vote_fraction = float(modality_vote_fraction)
        self.modality_total_vote_fraction = float(modality_total_vote_fraction)
        self.dynamic_routing = bool(dynamic_routing)
        if self.num_layers < 2:
            raise ValueError('transition boundary selection requires at least two layers')
        if self.feature_dim < 1 or self.num_classes < 2 or self.num_modalities < 1:
            raise ValueError('invalid transition selector dimensions')
        if self.folds < 2 or self.folds > self.num_classes:
            raise ValueError('transition selector folds must lie in [2, num_classes]')
        if not self.partition_seeds:
            raise ValueError('transition selector requires partition seeds')
        if self.min_score_epoch < 1 or self.stability_epochs < 1:
            raise ValueError('transition selector epoch controls must be positive')
        if self.deadline_epoch < self.min_score_epoch:
            raise ValueError('transition selector deadline precedes scoring')

        midpoint = max(0, self.num_layers // 2 - 1)
        self.register_buffer('selected_index', torch.tensor(midpoint, dtype=torch.long))
        self.register_buffer('selection_frozen', torch.zeros((), dtype=torch.bool))
        self.register_buffer('selection_failed', torch.zeros((), dtype=torch.bool))
        self.register_buffer('selection_frozen_at_epoch', torch.zeros((), dtype=torch.long))
        self.register_buffer('stable_candidate', torch.full((), -1, dtype=torch.long))
        self.register_buffer('stability_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        self.register_buffer('last_finalized_epoch', torch.zeros((), dtype=torch.long))
        self.register_buffer('last_reliability', torch.zeros(self.num_layers))
        self.register_buffer('last_view_gap', torch.zeros(self.num_layers))
        self.register_buffer('last_transition_score', torch.zeros(self.num_layers - 1))
        self.register_buffer('last_macro_votes', torch.zeros(self.num_layers - 1, dtype=torch.long))
        self.register_buffer(
            'last_modality_votes',
            torch.zeros(self.num_modalities, self.num_layers - 1, dtype=torch.long),
        )
        self.register_buffer('last_valid_macro_decisions', torch.zeros((), dtype=torch.long))
        self.register_buffer('last_valid_modality_decisions', torch.zeros((), dtype=torch.long))
        self.register_buffer('last_gate_passed', torch.zeros((), dtype=torch.bool))
        self.register_buffer('last_candidate_index', torch.tensor(midpoint, dtype=torch.long))
        self.register_buffer('routing_previous_index', torch.tensor(midpoint, dtype=torch.long))
        self.register_buffer('routing_switch_count', torch.zeros((), dtype=torch.long))
        self.register_buffer('routing_last_switch_at_epoch', torch.zeros((), dtype=torch.long))
        self.current_epoch = 0
        self._bank_sums = None
        self._bank_counts = None
        self._cell_occurrences = None

    @property
    def weights_frozen(self):
        return self.selection_frozen

    @property
    def weights_frozen_at_epoch(self):
        return self.selection_frozen_at_epoch

    @property
    def soft_weights(self):
        weights = self.last_reliability.new_zeros(self.num_layers)
        weights[int(self.selected_index.item())] = 1.0
        return weights

    def _clear_epoch_bank(self):
        self._bank_sums = None
        self._bank_counts = None
        self._cell_occurrences = None

    def start_epoch(self, epoch):
        self.current_epoch = int(epoch)
        self._clear_epoch_bank()

    def _ensure_bank(self, device):
        cells = self.num_modalities * self.num_classes * 2
        if self._bank_sums is None:
            self._bank_sums = torch.zeros(
                self.num_layers,
                cells * 2,
                self.feature_dim,
                device=device,
                dtype=torch.float32,
            )
            self._bank_counts = torch.zeros(
                cells * 2, device=device, dtype=torch.float64
            )
            self._cell_occurrences = torch.zeros(
                cells, device=device, dtype=torch.long
            )

    @torch.no_grad()
    def update(self, layer_features, labels, spectral_ids, view_ids):
        if self.selection_failed.item() or (
            self.selection_frozen.item() and not self.dynamic_routing
        ):
            return
        if len(layer_features) != self.num_layers:
            raise ValueError(
                'transition selector expected {} layers, got {}'.format(
                    self.num_layers, len(layer_features)
                )
            )
        device = layer_features[0].device
        self._ensure_bank(device)
        labels = labels.detach().long()
        spectral_ids = spectral_ids.detach().long()
        view_ids = view_ids.detach().long()
        if labels.numel() == 0:
            return
        if labels.min() < 0 or labels.max() >= self.num_classes:
            raise ValueError('transition selector label outside configured classes')
        if spectral_ids.min() < 0 or spectral_ids.max() >= self.num_modalities:
            raise ValueError('transition selector spectral id outside configured modalities')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('transition selector view id must be binary')

        normalized = F.normalize(
            torch.stack([feature.detach().float() for feature in layer_features]),
            dim=-1,
        )
        cell_indices = (
            (spectral_ids * self.num_classes + labels) * 2 + view_ids
        )
        slots = torch.empty_like(cell_indices)
        unique_cells = cell_indices.unique(sorted=True)
        for cell in unique_cells:
            positions = torch.nonzero(cell_indices.eq(cell), as_tuple=False).flatten()
            base = self._cell_occurrences[cell]
            slots[positions] = (
                base + torch.arange(positions.numel(), device=device)
            ).remainder(2)
            self._cell_occurrences[cell] += positions.numel()
        bank_indices = cell_indices * 2 + slots
        self._bank_sums.index_add_(1, bank_indices, normalized)
        self._bank_counts.index_add_(
            0,
            bank_indices,
            torch.ones(bank_indices.numel(), device=device, dtype=torch.float64),
        )
        self.num_updates.add_(1)

    def _identity_folds(self, seed, device):
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(seed))
        permutation = torch.randperm(self.num_classes, generator=generator)
        return [permutation[index::self.folds].to(device) for index in range(self.folds)]

    def _modality_metrics(self, sums, counts, modality, identities):
        modality_counts = counts[modality, identities]
        complete = modality_counts.gt(0).all(dim=(1, 2))
        identities = identities[complete]
        if identities.numel() < 2:
            return None
        current = sums[:, modality, identities]
        current_counts = counts[modality, identities]
        prototypes = F.normalize(
            current / current_counts[None, :, :, :, None].clamp_min(1.0),
            dim=-1,
        )
        ground_0 = prototypes[:, :, 0, 0]
        ground_1 = prototypes[:, :, 0, 1]
        aerial_0 = prototypes[:, :, 1, 0]
        aerial_1 = prototypes[:, :, 1, 1]
        ground = F.normalize(ground_0 + ground_1, dim=-1)
        aerial = F.normalize(aerial_0 + aerial_1, dim=-1)
        positive = (ground * aerial).sum(dim=-1)
        similarity = torch.einsum('lid,ljd->lij', ground, aerial)
        diagonal = torch.eye(
            identities.numel(), device=similarity.device, dtype=torch.bool
        )[None]
        similarity = similarity.masked_fill(diagonal, float('-inf'))
        hard_ground = similarity.max(dim=2).values
        hard_aerial = similarity.max(dim=1).values
        reliability = 0.5 * (
            positive.gt(hard_ground).float().mean(dim=1)
            + positive.gt(hard_aerial).float().mean(dim=1)
        )
        same_view = 0.5 * (
            (ground_0 * ground_1).sum(dim=-1)
            + (aerial_0 * aerial_1).sum(dim=-1)
        )
        view_gap = (same_view - positive).mean(dim=1)
        return reliability, view_gap

    @staticmethod
    def _transition_scores(reliability, view_gap):
        identity_maturity = (
            reliability[:-1] * reliability[1:]
        ).clamp_min(0).sqrt()
        sign_crossing = view_gap[:-1].gt(0) & view_gap[1:].le(0)
        if sign_crossing.any():
            # The selector has no gradient path, so a literal phase boundary is
            # preferable to a smooth surrogate that can again reward an early,
            # merely large view gap.
            return identity_maturity * sign_crossing.to(identity_maturity.dtype)
        # Some architectures may approach zero without crossing it.  In that
        # case select the most identity-mature downward transition.
        return identity_maturity * (view_gap[:-1] - view_gap[1:]).clamp_min(0)

    @torch.no_grad()
    def finish_epoch(self, epoch):
        epoch = int(epoch)
        if self.selection_failed.item() or (
            self.selection_frozen.item() and not self.dynamic_routing
        ):
            self._clear_epoch_bank()
            return self.stats()
        if self._bank_sums is None:
            return self.stats()

        sums = self._bank_sums
        counts = self._bank_counts
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        sums = sums.view(
            self.num_layers,
            self.num_modalities,
            self.num_classes,
            2,
            2,
            self.feature_dim,
        )
        counts = counts.view(self.num_modalities, self.num_classes, 2, 2)

        macro_metrics = []
        modality_metrics = [[] for _ in range(self.num_modalities)]
        macro_votes = torch.zeros_like(self.last_macro_votes)
        modality_votes = torch.zeros_like(self.last_modality_votes)
        for seed in self.partition_seeds:
            for identities in self._identity_folds(seed, sums.device):
                current = []
                for modality in range(self.num_modalities):
                    metrics = self._modality_metrics(
                        sums, counts, modality, identities
                    )
                    if metrics is None:
                        continue
                    reliability, view_gap = metrics
                    scores = self._transition_scores(reliability, view_gap)
                    modality_metrics[modality].append(
                        (reliability, view_gap, scores)
                    )
                    modality_votes[modality, scores.argmax()] += 1
                    current.append((reliability, view_gap))
                if len(current) != self.num_modalities:
                    continue
                reliability = torch.stack([item[0] for item in current]).mean(0)
                view_gap = torch.stack([item[1] for item in current]).mean(0)
                scores = self._transition_scores(reliability, view_gap)
                macro_metrics.append((reliability, view_gap, scores))
                macro_votes[scores.argmax()] += 1

        valid_macro = len(macro_metrics)
        valid_modality = sum(len(items) for items in modality_metrics)
        self.last_valid_macro_decisions.fill_(valid_macro)
        self.last_valid_modality_decisions.fill_(valid_modality)
        self.last_macro_votes.copy_(macro_votes)
        self.last_modality_votes.copy_(modality_votes)
        self.last_finalized_epoch.fill_(epoch)
        if macro_metrics:
            self.last_reliability.copy_(
                torch.stack([item[0] for item in macro_metrics]).mean(0)
            )
            self.last_view_gap.copy_(
                torch.stack([item[1] for item in macro_metrics]).mean(0)
            )
            self.last_transition_score.copy_(
                torch.stack([item[2] for item in macro_metrics]).mean(0)
            )

        gate_passed = False
        candidate = int(macro_votes.argmax().item()) if valid_macro else -1
        if epoch >= self.min_score_epoch and valid_macro:
            macro_required = math.ceil(self.macro_vote_fraction * valid_macro)
            per_modality_valid = [len(items) for items in modality_metrics]
            modality_required = [
                math.ceil(self.modality_vote_fraction * count)
                for count in per_modality_valid
            ]
            total_required = math.ceil(
                self.modality_total_vote_fraction * valid_modality
            )
            modality_candidate_votes = [
                int(modality_votes[modality, candidate].item())
                for modality in range(self.num_modalities)
            ]
            gate_passed = (
                int(macro_votes[candidate].item()) >= macro_required
                and all(
                    votes >= required
                    for votes, required in zip(
                        modality_candidate_votes, modality_required
                    )
                )
                and sum(modality_candidate_votes) >= total_required
            )
        self.last_gate_passed.fill_(gate_passed)
        self._apply_candidate(candidate, gate_passed, epoch)
        if epoch >= self.deadline_epoch and not self.selection_frozen.item():
            self.selection_failed.fill_(True)
        self._clear_epoch_bank()
        return self.stats()

    @torch.no_grad()
    def _apply_candidate(self, candidate, gate_passed, epoch):
        """Advance bootstrap or dynamic challenger state at an epoch boundary."""
        candidate = int(candidate)
        epoch = int(epoch)
        self.last_candidate_index.fill_(candidate)
        active = bool(self.selection_frozen.item())

        if not active:
            if candidate >= 0:
                self.selected_index.fill_(candidate)
            if gate_passed:
                if int(self.stable_candidate.item()) == candidate:
                    self.stability_count.add_(1)
                else:
                    self.stable_candidate.fill_(candidate)
                    self.stability_count.fill_(1)
                if int(self.stability_count.item()) >= self.stability_epochs:
                    self.selection_frozen.fill_(True)
                    self.selection_frozen_at_epoch.fill_(epoch + 1)
                    self.stable_candidate.fill_(-1)
                    self.stability_count.zero_()
            else:
                self.stable_candidate.fill_(-1)
                self.stability_count.zero_()
            return

        # ``selection_frozen`` means that hard routing is activated.  In the
        # dynamic variant the active route itself is not frozen: a different
        # gate-passing challenger must win for consecutive epochs before the
        # route changes for the next epoch.
        active_index = int(self.selected_index.item())
        if not gate_passed or candidate < 0 or candidate == active_index:
            self.stable_candidate.fill_(-1)
            self.stability_count.zero_()
            return
        if int(self.stable_candidate.item()) == candidate:
            self.stability_count.add_(1)
        else:
            self.stable_candidate.fill_(candidate)
            self.stability_count.fill_(1)
        if int(self.stability_count.item()) >= self.stability_epochs:
            self.routing_previous_index.fill_(active_index)
            self.selected_index.fill_(candidate)
            self.routing_switch_count.add_(1)
            self.routing_last_switch_at_epoch.fill_(epoch + 1)
            self.stable_candidate.fill_(-1)
            self.stability_count.zero_()

    def stats(self):
        index = int(self.selected_index.item())
        candidate_index = int(self.last_candidate_index.item())
        transition_index = min(index, self.num_layers - 2)
        return {
            'selected_layer': index + 1,
            'selector_utility': float(self.last_transition_score[transition_index]),
            'selector_reliability': float(self.last_reliability[index]),
            'selector_view_gap': float(self.last_view_gap[index]),
            'selector_updates': int(self.num_updates.item()),
            'selector_epoch': self.current_epoch,
            'selector_weights': tuple(float(value) for value in self.soft_weights),
            'selector_weight_max': 1.0,
            'selector_weight_entropy': 0.0,
            'selector_weights_frozen': bool(self.selection_frozen.item()),
            'selector_weights_frozen_at_epoch': int(
                self.selection_frozen_at_epoch.item()
            ),
            'transition_selection_failed': bool(self.selection_failed.item()),
            'transition_stability_count': int(self.stability_count.item()),
            'transition_last_finalized_epoch': int(self.last_finalized_epoch.item()),
            'transition_gate_passed': bool(self.last_gate_passed.item()),
            'transition_candidate_layer': candidate_index + 1 if candidate_index >= 0 else 0,
            'transition_dynamic_routing': self.dynamic_routing,
            'transition_switch_count': int(self.routing_switch_count.item()),
            'transition_last_switch_at_epoch': int(
                self.routing_last_switch_at_epoch.item()
            ),
            'transition_previous_layer': int(self.routing_previous_index.item()) + 1,
            'transition_reliability': tuple(
                float(value) for value in self.last_reliability
            ),
            'transition_view_gap': tuple(float(value) for value in self.last_view_gap),
            'transition_scores': tuple(
                float(value) for value in self.last_transition_score
            ),
            'transition_macro_votes': tuple(
                int(value) for value in self.last_macro_votes
            ),
            'transition_modality_votes': tuple(
                tuple(int(value) for value in row)
                for row in self.last_modality_votes
            ),
            'transition_valid_macro_decisions': int(
                self.last_valid_macro_decisions.item()
            ),
            'transition_valid_modality_decisions': int(
                self.last_valid_modality_decisions.item()
            ),
        }
