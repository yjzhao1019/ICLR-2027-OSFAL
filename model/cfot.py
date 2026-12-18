import torch
import torch.nn as nn
import torch.nn.functional as F


class CFOTModule(nn.Module):
    """OCSFA. Historical module/parameter names preserve released checkpoint keys."""

    def __init__(
        self,
        feature_dim,
        num_classes,
        num_spectral=3,
        num_views=2,
        center_align_ref_spectral_id=0,
        center_align_momentum=0.99,
        consistency_weight=1.0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_spectral = int(num_spectral)
        self.num_views = int(num_views)
        self.center_align_ref_spectral_id = int(center_align_ref_spectral_id)
        self.center_align_momentum = float(center_align_momentum)
        self.consistency_weight = float(consistency_weight)
        if not 0 <= self.center_align_ref_spectral_id < self.num_spectral:
            raise ValueError("reference modality is out of range")
        if not 0 <= self.center_align_momentum < 1:
            raise ValueError("EMA momentum must lie in [0, 1)")
        self.spectral_vectors = nn.Parameter(
            torch.zeros(self.num_spectral - 1, self.feature_dim, self.feature_dim)
        )
        self.register_buffer(
            "spectral_running_means", torch.zeros(self.num_spectral, self.feature_dim)
        )
        self.register_buffer(
            "spectral_running_mean_initialized", torch.zeros(self.num_spectral)
        )
        self.last_stats = {}

    def _apply_cayley(self, features, raw_matrix, inverse=False):
        matrix = self._cayley_matrix(raw_matrix, inverse=inverse)
        return (features.float() @ matrix.transpose(-1, -2)).to(features.dtype)

    @torch.no_grad()
    def update_center_alignment(self, features, spectral_ids, view_ids=None):
        self._update_axis_running_means(
            features,
            spectral_ids,
            self.spectral_running_means,
            self.spectral_running_mean_initialized,
            self.num_spectral,
        )

    def to_retrieval_space(self, features, spectral_ids, view_ids=None):
        output = features
        ref = self.center_align_ref_spectral_id
        for index in range(self.spectral_vectors.size(0)):
            modality = index if index < ref else index + 1
            mask = spectral_ids.eq(modality)
            if not mask.any():
                continue
            local = output[mask]
            ready = bool(self.spectral_running_mean_initialized[ref] > 0.5) and bool(
                self.spectral_running_mean_initialized[modality] > 0.5
            )
            if ready:
                centered = local.float() - self.spectral_running_means[modality]
                transformed = self._apply_cayley(
                    centered, self.spectral_vectors[index], inverse=True
                ).float()
                transformed = (transformed + self.spectral_running_means[ref]).to(
                    local.dtype
                )
            else:
                transformed = self._apply_cayley(
                    local, self.spectral_vectors[index], inverse=True
                )
            output = output.index_copy(
                0, mask.nonzero(as_tuple=False).squeeze(1), transformed
            )
        return output

    def forward(
        self, raw_features, labels, spectral_ids, view_ids, update_center_align=True
    ):
        if update_center_align:
            self.update_center_alignment(raw_features, spectral_ids, view_ids)
        canonical = self.to_retrieval_space(raw_features, spectral_ids, view_ids)
        (consistency, identities) = self._batch_consistency_loss(
            canonical, labels, spectral_ids, view_ids
        )
        loss = self.consistency_weight * consistency
        loss = loss + self.spectral_vectors.sum() * 0.0
        self.last_stats = {
            "loss": loss.detach(),
            "consistency_loss": consistency.detach(),
            "batch_identities": identities,
        }
        return (canonical, loss)

    def _cayley_matrix(self, raw_matrix, inverse=False):
        raw_matrix = raw_matrix.float()
        skew = 0.5 * (raw_matrix - raw_matrix.transpose(-1, -2))
        identity = torch.eye(self.feature_dim, dtype=skew.dtype, device=skew.device)
        lhs = identity - skew if inverse else identity + skew
        rhs = identity + skew if inverse else identity - skew
        return torch.linalg.solve(lhs, rhs)

    @staticmethod
    def _distributed_sum(tensor):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        return tensor

    @torch.no_grad()
    def _update_axis_running_means(
        self, features, domain_ids, running_means, initialized, domain_count
    ):
        detached = features.detach().float()
        for domain_id in range(domain_count):
            mask = domain_ids.eq(domain_id)
            if mask.any():
                total = detached[mask].sum(dim=0)
                count = detached.new_tensor(float(mask.sum().item()))
            else:
                total = detached.new_zeros(self.feature_dim)
                count = detached.new_tensor(0.0)
            self._distributed_sum(total)
            self._distributed_sum(count)
            if float(count.item()) <= 0.0:
                continue
            batch_mean = total / count.clamp_min(1.0)
            if float(initialized[domain_id].item()) < 0.5:
                running_means[domain_id].copy_(batch_mean)
                initialized[domain_id].fill_(1.0)
            else:
                momentum = self.center_align_momentum
                running_means[domain_id].mul_(momentum).add_(
                    batch_mean, alpha=1.0 - momentum
                )

    def _balanced_cell_centers(self, features, labels, spectral_ids, view_ids):
        keys = (
            labels * (self.num_spectral * self.num_views)
            + spectral_ids * self.num_views
            + view_ids
        )
        (unique_keys, inverse) = torch.unique(keys, sorted=True, return_inverse=True)
        sums = features.new_zeros(unique_keys.numel(), features.size(1))
        counts = features.new_zeros(unique_keys.numel())
        sums.index_add_(0, inverse, features)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype))
        centers = F.normalize(sums / counts.clamp_min(1.0).unsqueeze(1), dim=1)
        return (unique_keys, centers, counts)

    def _batch_consistency_loss(
        self, canonical_features, labels, spectral_ids, view_ids
    ):
        normalized = F.normalize(canonical_features, dim=1)
        (keys, centers, _) = self._balanced_cell_centers(
            normalized, labels, spectral_ids, view_ids
        )
        cells_per_identity = self.num_spectral * self.num_views
        center_ids = keys // cells_per_identity
        losses = []
        valid_identities = 0
        for identity in torch.unique(center_ids):
            identity_centers = centers[center_ids.eq(identity)]
            if identity_centers.size(0) < 2:
                continue
            identity_center = F.normalize(
                identity_centers.mean(dim=0, keepdim=True), dim=1
            )
            losses.append(
                (1.0 - F.cosine_similarity(identity_centers, identity_center)).mean()
            )
            valid_identities += 1
        if not losses:
            return (canonical_features.new_tensor(0.0), 0)
        return (torch.stack(losses).mean(), valid_identities)
