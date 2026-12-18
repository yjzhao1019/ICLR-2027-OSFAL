"""Dynamic view-balanced neighborhood reconstruction for supervised ReID.

The memory and graph are training-only.  Neighborhoods are rebuilt after
every epoch independently inside each (identity, modality) group, with
separate same-view and cross-view quotas.  The current CLS feature reconstructs
a stop-gradient soft neighborhood distribution; no inference module is added.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _distributed():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


class DynamicViewNeighborhoodReconstruction:
    def __init__(
            self,
            metadata,
            feature_dim,
            same_view_k=10,
            cross_view_k=10,
            temperature=0.10,
            label_smoothing=0.10,
            memory_momentum=0.90):
        self.pids = torch.as_tensor(metadata['pids'], dtype=torch.long)
        self.modalities = torch.as_tensor(metadata['modalities'], dtype=torch.long)
        self.views = torch.as_tensor(metadata['views'], dtype=torch.long)
        self.cameras = torch.as_tensor(metadata['cameras'], dtype=torch.long)
        lengths = {
            self.pids.numel(), self.modalities.numel(), self.views.numel(),
            self.cameras.numel(),
        }
        if len(lengths) != 1:
            raise ValueError('DVNR metadata fields must have equal lengths')
        self.num_samples = self.pids.numel()
        self.feature_dim = int(feature_dim)
        self.same_view_k = int(same_view_k)
        self.cross_view_k = int(cross_view_k)
        self.neighbor_k = self.same_view_k + self.cross_view_k
        self.temperature = float(temperature)
        self.label_smoothing = float(label_smoothing)
        self.memory_momentum = float(memory_momentum)
        if self.same_view_k < 0 or self.cross_view_k < 0 or self.neighbor_k <= 0:
            raise ValueError('DVNR neighbor quotas must be non-negative and non-empty')
        if self.temperature <= 0:
            raise ValueError('DVNR temperature must be positive')
        if not 0 <= self.label_smoothing < 1:
            raise ValueError('DVNR label smoothing must be in [0, 1)')
        if not 0 <= self.memory_momentum < 1:
            raise ValueError('DVNR memory momentum must be in [0, 1)')

        # CPU FP16 keeps the 92k x 768 memory near 135 MiB.
        self.memory = torch.zeros(
            self.num_samples, self.feature_dim, dtype=torch.float16
        )
        self.seen = torch.zeros(self.num_samples, dtype=torch.bool)
        self.selected_indices = torch.full(
            (self.num_samples, self.neighbor_k), -1, dtype=torch.long
        )
        self.neighbor_weights = torch.zeros(
            (self.num_samples, self.neighbor_k), dtype=torch.float16
        )
        self.reliability = torch.zeros(self.num_samples, dtype=torch.float32)
        self.reference_features = self.memory.clone()
        self.reference_seen = self.seen.clone()
        self.position_in_group = torch.full(
            (self.num_samples,), -1, dtype=torch.long
        )
        self.active_groups = {}
        self.completed_graph_epoch = 0
        self.last_graph_stats = {}
        self.reset_training_stats()
        self._groups = self._build_static_groups()

    def _build_static_groups(self):
        groups = {}
        for sample_id in range(self.num_samples):
            key = (int(self.pids[sample_id]), int(self.modalities[sample_id]))
            groups.setdefault(key, []).append(sample_id)
        return {
            key: torch.as_tensor(value, dtype=torch.long)
            for key, value in groups.items()
        }

    def reset_training_stats(self):
        self._loss_sum = 0.0
        self._active_anchor_sum = 0
        self._reliability_sum = 0.0
        self._steps = 0

    @torch.no_grad()
    def update_memory(self, features, sample_ids):
        sample_ids = sample_ids.detach().long()
        features = F.normalize(features.detach().float(), dim=1).to(torch.float16)
        if _distributed():
            gathered_ids = [torch.empty_like(sample_ids) for _ in range(dist.get_world_size())]
            gathered_features = [torch.empty_like(features) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered_ids, sample_ids)
            dist.all_gather(gathered_features, features)
            sample_ids = torch.cat(gathered_ids, dim=0)
            features = torch.cat(gathered_features, dim=0)

        sample_ids = sample_ids.cpu()
        features = features.cpu().float()
        unique_ids, inverse = torch.unique(sample_ids, sorted=True, return_inverse=True)
        sums = torch.zeros(unique_ids.numel(), self.feature_dim, dtype=torch.float32)
        sums.index_add_(0, inverse, features)
        counts = torch.bincount(inverse, minlength=unique_ids.numel()).float().unsqueeze(1)
        updates = F.normalize(sums / counts, dim=1).to(torch.float16)

        old_seen = self.seen[unique_ids]
        if old_seen.any():
            ids = unique_ids[old_seen]
            mixed = (
                self.memory_momentum * self.memory[ids].float()
                + (1.0 - self.memory_momentum) * updates[old_seen].float()
            )
            self.memory[ids] = F.normalize(mixed, dim=1).to(torch.float16)
        if (~old_seen).any():
            ids = unique_ids[~old_seen]
            self.memory[ids] = updates[~old_seen]
        self.seen[unique_ids] = True

    @staticmethod
    def _topk_masked(similarity, mask, k):
        result = torch.empty(
            similarity.size(0), 0, dtype=torch.long, device=similarity.device
        )
        if k <= 0 or not mask.any():
            return result
        eligible_per_row = mask.sum(dim=1)
        max_k = min(int(k), int(eligible_per_row.max().item()))
        if max_k <= 0:
            return result
        scores = similarity.masked_fill(~mask, -torch.inf)
        values, indices = scores.topk(max_k, dim=1)
        return indices.masked_fill(~torch.isfinite(values), -1)

    def _build_group_graph(self, members, device):
        members_device = members.to(device)
        features = F.normalize(
            self.memory[members].to(device=device, dtype=torch.float32), dim=1
        )
        local_views = self.views[members].to(device)
        n = members.numel()
        similarity = features @ features.t()
        diagonal = torch.eye(n, dtype=torch.bool, device=device)
        same_mask = local_views[:, None].eq(local_views[None, :]) & ~diagonal
        cross_mask = local_views[:, None].ne(local_views[None, :])
        same = self._topk_masked(similarity, same_mask, self.same_view_k)
        cross = self._topk_masked(similarity, cross_mask, self.cross_view_k)
        selected_local = torch.cat((same, cross), dim=1)
        if selected_local.size(1) < self.neighbor_k:
            padding = torch.full(
                (n, self.neighbor_k - selected_local.size(1)),
                -1,
                dtype=torch.long,
                device=device,
            )
            selected_local = torch.cat((selected_local, padding), dim=1)

        valid = selected_local.ge(0)
        adjacency = torch.zeros(n, n, dtype=torch.bool, device=device)
        rows = torch.arange(n, device=device).unsqueeze(1).expand_as(selected_local)
        adjacency[rows[valid], selected_local[valid]] = True
        mutual = adjacency & adjacency.t()
        adjacency_float = adjacency.float()
        intersection = adjacency_float @ adjacency_float.t()
        degree = adjacency_float.sum(dim=1)
        union = degree[:, None] + degree[None, :] - intersection
        overlap = intersection / union.clamp_min(1.0)
        edge_matrix = overlap * mutual.float()

        safe_local = selected_local.clamp_min(0)
        weights = edge_matrix.gather(1, safe_local) * valid.float()
        selected_global = torch.full_like(selected_local, -1)
        selected_global[valid] = members_device[selected_local[valid]]

        old = self.selected_indices[members].to(device)
        old_valid = old.ge(0)
        matches = (
            selected_global.unsqueeze(2).eq(old.unsqueeze(1))
            & valid.unsqueeze(2)
            & old_valid.unsqueeze(1)
        )
        temporal_intersection = matches.any(dim=2).sum(dim=1).float()
        temporal_union = (
            valid.sum(dim=1).float() + old_valid.sum(dim=1).float()
            - temporal_intersection
        )
        temporal = temporal_intersection / temporal_union.clamp_min(1.0)
        mutual_fraction = mutual.sum(dim=1).float() / degree.clamp_min(1.0)
        no_old_graph = old_valid.sum(dim=1).eq(0)
        temporal = torch.where(no_old_graph, mutual_fraction, temporal)
        reliability = torch.sqrt((mutual_fraction * temporal).clamp_min(0.0))
        reliability = reliability * weights.sum(dim=1).gt(0).float()

        selected_views = torch.zeros_like(selected_local)
        selected_views[valid] = local_views[selected_local[valid]]
        cross_edges = (
            valid
            & selected_views.ne(local_views[:, None])
            & weights.gt(0)
        ).sum()
        weighted_edges = weights.gt(0).sum()
        stats = {
            'mutual_fraction_sum': float(mutual_fraction.sum().item()),
            'temporal_stability_sum': float(temporal.sum().item()),
            'reliability_sum': float(reliability.sum().item()),
            'anchor_count': int(n),
            'weighted_edge_count': int(weighted_edges.item()),
            'cross_view_weighted_edge_count': int(cross_edges.item()),
        }
        return (
            selected_global.cpu(), weights.to(torch.float16).cpu(),
            reliability.cpu(), stats,
        )

    @torch.no_grad()
    def finish_epoch(self, epoch, device):
        total = {
            'mutual_fraction_sum': 0.0,
            'temporal_stability_sum': 0.0,
            'reliability_sum': 0.0,
            'anchor_count': 0,
            'weighted_edge_count': 0,
            'cross_view_weighted_edge_count': 0,
        }
        new_selected = torch.full_like(self.selected_indices, -1)
        new_weights = torch.zeros_like(self.neighbor_weights)
        new_reliability = torch.zeros_like(self.reliability)
        active_groups = {}
        position_in_group = torch.full_like(self.position_in_group, -1)

        for key, all_members in self._groups.items():
            members = all_members[self.seen[all_members]]
            if members.numel() < 2:
                continue
            selected, weights, reliability, stats = self._build_group_graph(
                members, device
            )
            new_selected[members] = selected
            new_weights[members] = weights
            new_reliability[members] = reliability
            active_groups[key] = members
            position_in_group[members] = torch.arange(members.numel())
            for name in total:
                total[name] += stats[name]

        self.selected_indices = new_selected
        self.neighbor_weights = new_weights
        self.reliability = new_reliability
        self.reference_features = self.memory.clone()
        self.reference_seen = self.seen.clone()
        self.active_groups = active_groups
        self.position_in_group = position_in_group
        self.completed_graph_epoch = int(epoch)

        anchors = max(1, total['anchor_count'])
        edges = max(1, total['weighted_edge_count'])
        self.last_graph_stats = {
            'epoch': int(epoch),
            'seen_samples': int(self.seen.sum().item()),
            'seen_fraction': float(self.seen.float().mean().item()),
            'active_groups': len(active_groups),
            'mean_mutual_fraction': total['mutual_fraction_sum'] / anchors,
            'mean_temporal_stability': total['temporal_stability_sum'] / anchors,
            'mean_reliability': total['reliability_sum'] / anchors,
            'weighted_edges': total['weighted_edge_count'],
            'cross_view_weighted_edge_fraction': (
                total['cross_view_weighted_edge_count'] / edges
            ),
        }
        return dict(self.last_graph_stats)

    def loss(self, current_features, sample_ids):
        if self.completed_graph_epoch <= 0:
            return current_features.sum() * 0.0, {
                'active_anchors': 0,
                'mean_reliability': 0.0,
            }
        sample_ids_cpu = sample_ids.detach().long().cpu()
        reliability = self.reliability[sample_ids_cpu]
        eligible = reliability.gt(0) & self.reference_seen[sample_ids_cpu]
        if not eligible.any():
            return current_features.sum() * 0.0, {
                'active_anchors': 0,
                'mean_reliability': 0.0,
            }

        features = F.normalize(current_features.float(), dim=1)
        device = features.device
        modality_numerators = {}
        modality_denominators = {}
        eligible_rows = torch.where(eligible)[0]
        keys = {}
        for row in eligible_rows.tolist():
            sample_id = int(sample_ids_cpu[row])
            key = (int(self.pids[sample_id]), int(self.modalities[sample_id]))
            keys.setdefault(key, []).append(row)

        active_anchor_count = 0
        reliability_sum = 0.0
        for key, rows_list in keys.items():
            members = self.active_groups.get(key)
            if members is None or members.numel() < 2:
                continue
            rows = torch.as_tensor(rows_list, dtype=torch.long, device=device)
            anchor_ids = sample_ids_cpu[rows_list]
            references = F.normalize(
                self.reference_features[members].to(
                    device=device, dtype=torch.float32
                ),
                dim=1,
            )
            logits = features[rows] @ references.t() / self.temperature
            self_positions = self.position_in_group[anchor_ids].to(device)
            logits.scatter_(1, self_positions.unsqueeze(1), -1e4)

            group_size = members.numel()
            target = torch.full_like(
                logits, self.label_smoothing / float(group_size - 1)
            )
            target.scatter_(1, self_positions.unsqueeze(1), 0.0)
            for local_row, anchor_id in enumerate(anchor_ids.tolist()):
                neighbors = self.selected_indices[anchor_id]
                weights = self.neighbor_weights[anchor_id].float()
                valid = neighbors.ge(0) & weights.gt(0)
                if not valid.any():
                    continue
                positions = self.position_in_group[neighbors[valid]]
                valid_positions = positions.ge(0)
                positions = positions[valid_positions].to(device)
                local_weights = weights[valid][valid_positions].to(
                    device=device, dtype=target.dtype
                )
                if positions.numel() == 0 or local_weights.sum() <= 0:
                    continue
                local_weights = local_weights / local_weights.sum()
                target[local_row].index_add_(
                    0, positions, (1.0 - self.label_smoothing) * local_weights
                )

            log_prob = F.log_softmax(logits, dim=1)
            per_anchor = F.kl_div(log_prob, target, reduction='none').sum(dim=1)
            anchor_reliability = self.reliability[anchor_ids].to(device)
            modality = key[1]
            weighted = (per_anchor * anchor_reliability).sum()
            denominator = anchor_reliability.sum()
            modality_numerators[modality] = (
                modality_numerators.get(modality, 0.0) + weighted
            )
            modality_denominators[modality] = (
                modality_denominators.get(modality, 0.0) + denominator
            )
            active_anchor_count += len(rows_list)
            reliability_sum += float(anchor_reliability.detach().sum().item())

        modality_losses = [
            modality_numerators[modality]
            / modality_denominators[modality].clamp_min(1e-12)
            for modality in sorted(modality_numerators)
            if float(modality_denominators[modality].detach()) > 0
        ]
        if not modality_losses:
            loss = current_features.sum() * 0.0
        else:
            loss = torch.stack(modality_losses).mean()

        self._loss_sum += float(loss.detach().item())
        self._active_anchor_sum += active_anchor_count
        self._reliability_sum += reliability_sum
        self._steps += 1
        return loss, {
            'active_anchors': active_anchor_count,
            'mean_reliability': reliability_sum / max(1, active_anchor_count),
        }

    def training_stats(self, device):
        values = torch.tensor(
            [
                self._loss_sum,
                float(self._active_anchor_sum),
                self._reliability_sum,
                float(self._steps),
            ],
            dtype=torch.float64,
            device=device,
        )
        if _distributed():
            dist.all_reduce(values)
        loss_sum, anchors, reliability_sum, steps = values.tolist()
        return {
            'mean_loss': loss_sum / max(1.0, steps),
            'active_anchors': int(anchors),
            'mean_reliability': reliability_sum / max(1.0, anchors),
        }

    def state_dict(self):
        return {
            'memory': self.memory,
            'seen': self.seen,
            'selected_indices': self.selected_indices,
            'neighbor_weights': self.neighbor_weights,
            'reliability': self.reliability,
            'completed_graph_epoch': self.completed_graph_epoch,
            'last_graph_stats': self.last_graph_stats,
        }

    def load_state_dict(self, state):
        for name in (
                'memory', 'seen', 'selected_indices', 'neighbor_weights',
                'reliability'):
            value = state[name]
            expected = getattr(self, name)
            if value.shape != expected.shape:
                raise ValueError(
                    'DVNR {} shape mismatch: {} versus {}'.format(
                        name, tuple(value.shape), tuple(expected.shape)
                    )
                )
            setattr(self, name, value.cpu().clone())
        self.completed_graph_epoch = int(state.get('completed_graph_epoch', 0))
        self.last_graph_stats = dict(state.get('last_graph_stats', {}))
        self.reference_features = self.memory.clone()
        self.reference_seen = self.seen.clone()
        self.active_groups = {}
        self.position_in_group.fill_(-1)
        for key, all_members in self._groups.items():
            members = all_members[self.reference_seen[all_members]]
            if members.numel() < 2:
                continue
            self.active_groups[key] = members
            self.position_in_group[members] = torch.arange(members.numel())
        self.reset_training_stats()


def _self_test():
    torch.manual_seed(7)
    metadata = {'pids': [], 'modalities': [], 'views': [], 'cameras': []}
    for pid in range(2):
        for modality in range(3):
            for view in range(2):
                for _ in range(3):
                    metadata['pids'].append(pid)
                    metadata['modalities'].append(modality)
                    metadata['views'].append(view)
                    metadata['cameras'].append(5 if view else 0)
    module = DynamicViewNeighborhoodReconstruction(
        metadata, feature_dim=16, same_view_k=2, cross_view_k=2
    )
    sample_ids = torch.arange(len(metadata['pids']))
    features = F.normalize(torch.randn(sample_ids.numel(), 16), dim=1)
    module.update_memory(features, sample_ids)
    first = module.finish_epoch(1, torch.device('cpu'))
    assert first['seen_samples'] == sample_ids.numel()
    features = F.normalize(features + 0.01 * torch.randn_like(features), dim=1)
    module.update_memory(features, sample_ids)
    second = module.finish_epoch(2, torch.device('cpu'))
    assert second['weighted_edges'] > 0
    current = features.clone().requires_grad_(True)
    loss, stats = module.loss(current, sample_ids)
    assert torch.isfinite(loss) and stats['active_anchors'] > 0
    loss.backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()
    state = module.state_dict()
    restored = DynamicViewNeighborhoodReconstruction(
        metadata, feature_dim=16, same_view_k=2, cross_view_k=2
    )
    restored.load_state_dict(state)
    assert restored.completed_graph_epoch == 2
    print('DVNR self-test passed:', second, stats)


if __name__ == '__main__':
    _self_test()
