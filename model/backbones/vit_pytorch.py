""" Vision Transformer (ViT) in PyTorch

A PyTorch implement of Vision Transformers as described in
'An Image Is Worth 16 x 16 Words: Transformers for Image Recognition at Scale' - https://arxiv.org/abs/2010.11929

The official jax code is released and available at https://github.com/google-research/vision_transformer

Status/TODO:
* Models updated to be compatible with official impl. Args added to support backward compat for old PyTorch weights.
* Weights ported from official jax impl for 384x384 base and small models, 16x16 and 32x32 patches.
* Trained (supervised on ImageNet-1k) my custom 'small' patch model to 77.9, 'base' to 79.4 top-1 with this code.
* Hopefully find time and GPUs for SSL or unsupervised pretraining on OpenImages w/ ImageNet fine-tune in future.

Acknowledgments:
* The paper authors for releasing code and weights, thanks!
* I fixed my class token impl based on Phil Wang's https://github.com/lucidrains/vit-pytorch ... check it out
for some einops/einsum fun
* Simple transformer style inspired by Andrej Karpathy's https://github.com/karpathy/minGPT
* Bert reference code checks against Huggingface Transformers and Tensorflow Bert

Hacked together by / Copyright 2020 Ross Wightman
"""
import math
from functools import partial
from itertools import repeat

import torch
import torch.nn as nn
import torch.nn.functional as F
import collections.abc as container_abcs


# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, container_abcs.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)
to_2tuple = _ntuple(2)


class ProgressiveViewSemanticSidecar(nn.Module):
    """Shared low-rank cross-attention sidecar for progressive view semantics."""

    def __init__(
        self,
        feature_dim,
        num_layers,
        num_tokens=4,
        rank=16,
        max_relative_norm=0.05,
    ):
        super().__init__()
        feature_dim = int(feature_dim)
        num_layers = int(num_layers)
        num_tokens = int(num_tokens)
        rank = int(rank)
        max_relative_norm = float(max_relative_norm)
        if num_layers <= 0:
            raise ValueError('sidecar num_layers must be positive')
        if num_tokens <= 0:
            raise ValueError('PROGRESSIVE_VIEW_SIDECAR_NUM_TOKENS must be positive')
        if not 0 < rank <= feature_dim:
            raise ValueError('PROGRESSIVE_VIEW_SIDECAR_RANK must be in [1, feature_dim]')
        if not 0.0 < max_relative_norm <= 1.0:
            raise ValueError(
                'PROGRESSIVE_VIEW_SIDECAR_MAX_RELATIVE_NORM must be in (0, 1]'
            )

        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.num_tokens = num_tokens
        self.rank = rank
        self.max_relative_norm = max_relative_norm

        self.semantic_tokens = nn.Parameter(torch.empty(1, num_tokens, feature_dim))
        self.view_embedding = nn.Parameter(torch.empty(2, num_tokens, feature_dim))
        self.depth_embedding = nn.Parameter(
            torch.empty(num_layers, num_tokens, feature_dim)
        )
        self.query_norm = nn.LayerNorm(feature_dim)
        self.patch_norm = nn.LayerNorm(feature_dim)
        self.query = nn.Linear(feature_dim, rank, bias=False)
        self.key = nn.Linear(feature_dim, rank, bias=False)
        self.value = nn.Linear(feature_dim, rank, bias=False)
        self.update_projection = nn.Linear(rank, feature_dim, bias=False)
        self.update_gates = nn.Parameter(torch.full((num_layers,), 0.1))
        self.summary_norm = nn.LayerNorm(feature_dim)
        self.fusion_down = nn.Linear(feature_dim, rank, bias=False)
        self.fusion_up = nn.Linear(rank, feature_dim, bias=False)

        nn.init.normal_(self.semantic_tokens, std=0.02)
        nn.init.normal_(self.view_embedding, std=0.02)
        nn.init.normal_(self.depth_embedding, std=0.02)
        for module in (
            self.query,
            self.key,
            self.value,
            self.update_projection,
            self.fusion_down,
        ):
            nn.init.normal_(module.weight, std=0.02)
        # Exact identity at deployment: the side branch is initially invisible
        # to UAD/CFOT and has to earn its residual through training.
        nn.init.zeros_(self.fusion_up.weight)

    def initial_tokens(self, batch_size, device, dtype):
        return self.semantic_tokens.to(device=device, dtype=dtype).expand(
            int(batch_size), -1, -1
        )

    def update(self, side_tokens, patch_tokens, view_ids, layer_index):
        if not 0 <= int(layer_index) < self.num_layers:
            raise ValueError('sidecar layer_index is out of range')
        view_ids = view_ids.to(side_tokens.device).long()
        if view_ids.ndim != 1 or view_ids.numel() != side_tokens.size(0):
            raise ValueError('view_ids must provide one id per sidecar sample')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('sidecar view_ids must be binary Ground/Aerial labels')

        conditioning = (
            self.view_embedding[view_ids] + self.depth_embedding[int(layer_index)]
        ).to(side_tokens.dtype)
        queries = self.query(self.query_norm(side_tokens + conditioning))
        normalized_patches = self.patch_norm(patch_tokens)
        keys = self.key(normalized_patches)
        values = self.value(normalized_patches)
        attention = torch.softmax(
            torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(self.rank),
            dim=-1,
        )
        update = self.update_projection(torch.matmul(attention, values))
        gate = torch.tanh(self.update_gates[int(layer_index)]).to(update.dtype)
        return side_tokens + gate * update

    def fuse(self, cls_feature, side_tokens):
        summary = self.summary_norm(side_tokens).mean(dim=1)
        raw_delta = self.fusion_up(F.gelu(self.fusion_down(summary)))
        cls_norm = cls_feature.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_delta_norm = raw_delta.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_relative_norm = raw_delta_norm / cls_norm
        bounded_relative_norm = self.max_relative_norm * torch.tanh(
            raw_relative_norm / self.max_relative_norm
        )
        delta = raw_delta * (bounded_relative_norm / raw_delta_norm).to(raw_delta.dtype)
        relative_norm = delta.float().norm(dim=-1) / cls_norm.squeeze(-1)
        stats = {
            'relative_norm': float(relative_norm.mean().detach()),
            'max_relative_norm': float(relative_norm.max().detach()),
            'side_token_norm': float(side_tokens.float().norm(dim=-1).mean().detach()),
        }
        return cls_feature + delta, summary, stats


class ViewCanonicalCLSPooling(nn.Module):
    """Read detached patches with view-conditioned queries and correct CLS."""

    def __init__(
        self,
        feature_dim,
        num_queries=4,
        rank=32,
        max_relative_norm=0.05,
        view_dropout=0.20,
        attention_temperature=0.0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_queries = int(num_queries)
        self.rank = int(rank)
        self.max_relative_norm = float(max_relative_norm)
        self.view_dropout = float(view_dropout)
        self.attention_temperature = float(attention_temperature)
        if self.num_queries <= 0:
            raise ValueError('VIEW_CANONICAL_POOLING_NUM_QUERIES must be positive')
        if not 0 < self.rank <= self.feature_dim:
            raise ValueError(
                'VIEW_CANONICAL_POOLING_RANK must be in [1, feature_dim]'
            )
        if not 0.0 <= self.max_relative_norm <= 1.0:
            raise ValueError(
                'VIEW_CANONICAL_POOLING_MAX_RELATIVE_NORM must be in [0, 1]; '
                'zero disables the bound'
            )
        if not 0.0 <= self.view_dropout < 1.0:
            raise ValueError('VIEW_CANONICAL_POOLING_VIEW_DROPOUT must be in [0, 1)')
        if self.attention_temperature < 0.0:
            raise ValueError(
                'VIEW_CANONICAL_POOLING_ATTENTION_TEMPERATURE must be non-negative'
            )

        self.patch_norm = nn.LayerNorm(self.feature_dim)
        self.key_projection = nn.Linear(
            self.feature_dim, self.rank, bias=False
        )
        self.canonical_queries = nn.Parameter(
            torch.empty(self.num_queries, self.rank)
        )
        self.view_query_offsets = nn.Parameter(
            torch.zeros(2, self.num_queries, self.rank)
        )
        part_dim = self.num_queries * self.feature_dim
        self.part_norm = nn.LayerNorm(part_dim)
        self.down_projection = nn.Linear(part_dim, self.rank, bias=False)
        self.up_projection = nn.Linear(
            self.rank, self.feature_dim, bias=False
        )

        nn.init.normal_(self.canonical_queries, std=0.02)
        nn.init.normal_(self.key_projection.weight, std=0.02)
        nn.init.normal_(self.down_projection.weight, std=0.02)
        nn.init.zeros_(self.up_projection.weight)

    def _queries(self, view_ids):
        offsets = self.view_query_offsets[view_ids]
        if self.training and self.view_dropout > 0.0:
            keep = torch.rand(
                view_ids.size(0), 1, 1, device=view_ids.device
            ).ge(self.view_dropout)
            offsets = offsets * keep.to(offsets.dtype)
            dropout_fraction = 1.0 - keep.float().mean()
        else:
            dropout_fraction = offsets.new_zeros(())
        queries = self.canonical_queries.unsqueeze(0) + offsets
        return F.normalize(queries.float(), dim=-1), dropout_fraction

    def forward(self, tokens, view_ids):
        if tokens.ndim != 3 or tokens.size(-1) != self.feature_dim:
            raise ValueError(
                'view canonical pooling tokens must be [batch, tokens, feature_dim]'
            )
        if tokens.size(1) < 2:
            raise ValueError('view canonical pooling requires patch tokens')
        view_ids = view_ids.to(tokens.device).long()
        if view_ids.ndim != 1 or view_ids.numel() != tokens.size(0):
            raise ValueError('view_ids must provide one id per token sequence')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('view_ids must be binary Ground/Aerial labels')

        cls_feature = tokens[:, 0]
        patches = tokens[:, 1:].detach()
        keys = F.normalize(
            self.key_projection(self.patch_norm(patches)).float(), dim=-1
        )
        queries, dropout_fraction = self._queries(view_ids)
        logits = torch.matmul(queries, keys.transpose(-1, -2))
        if self.attention_temperature > 0.0:
            scaled_logits = logits / self.attention_temperature
        else:
            scaled_logits = logits / math.sqrt(self.rank)
        attention = torch.softmax(scaled_logits, dim=-1)
        parts = torch.matmul(attention.to(patches.dtype), patches).flatten(1)
        raw_delta = self.up_projection(
            F.gelu(self.down_projection(self.part_norm(parts)))
        )

        cls_norm = cls_feature.detach().float().norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        raw_delta_norm = raw_delta.float().norm(dim=-1, keepdim=True)
        if self.max_relative_norm > 0.0:
            maximum = self.max_relative_norm * cls_norm
            scale = (maximum / (raw_delta_norm + 1e-12)).clamp(max=1.0)
            delta = (raw_delta.float() * scale).to(cls_feature.dtype)
        else:
            delta = raw_delta.to(cls_feature.dtype)
        corrected_cls = cls_feature + delta
        loss_feature = cls_feature.detach() + delta
        output = torch.cat((corrected_cls.unsqueeze(1), tokens[:, 1:]), dim=1)

        relative_norm = delta.float().norm(dim=-1) / cls_norm.squeeze(-1)
        raw_entropy = -(
            attention.clamp_min(1e-12) * attention.clamp_min(1e-12).log()
        ).sum(dim=-1)
        entropy = raw_entropy / math.log(attention.size(-1))
        normalized_attention = F.normalize(attention, dim=-1)
        query_similarity = torch.matmul(
            normalized_attention, normalized_attention.transpose(-1, -2)
        )
        if self.num_queries > 1:
            query_overlap = (
                query_similarity.sum(dim=(-1, -2)) - self.num_queries
            ) / (self.num_queries * (self.num_queries - 1))
        else:
            query_overlap = query_similarity.new_zeros(tokens.size(0))
        stats = {
            'canonical_residual_norm': float(relative_norm.mean().detach()),
            'canonical_max_residual_norm': float(relative_norm.max().detach()),
            'canonical_attention_entropy': float(entropy.mean().detach()),
            'canonical_attention_max_probability': float(
                attention.max(dim=-1).values.mean().detach()
            ),
            'canonical_effective_patch_count': float(
                raw_entropy.exp().mean().detach()
            ),
            'canonical_query_overlap': float(query_overlap.mean().detach()),
            'canonical_logit_std': float(scaled_logits.std().detach()),
            'canonical_view_dropout': float(dropout_fraction.detach()),
        }
        return output, loss_feature, stats


class FullRankViewCLSQueryRouter(nn.Module):
    """Shared full-rank view-conditioned rotation tangent for CLS queries.

    A single skew-symmetric generator is reused in every Transformer block.
    It changes only the CLS query inside self-attention; keys, values and the
    residual token stream remain the native block representation.  The
    spherical retraction preserves the query norm and identity initialization
    is exact because the raw generator starts at zero.
    """

    def __init__(self, feature_dim, view_dropout=0.20):
        super().__init__()
        feature_dim = int(feature_dim)
        view_dropout = float(view_dropout)
        if feature_dim <= 0:
            raise ValueError('feature_dim must be positive')
        if not 0.0 <= view_dropout < 1.0:
            raise ValueError('VIEW_CLS_QUERY_DROPOUT must be in [0, 1)')
        self.feature_dim = feature_dim
        self.view_dropout = view_dropout
        self.raw_generator = nn.Parameter(torch.zeros(feature_dim, feature_dim))
        self.state_norm = nn.LayerNorm(feature_dim)
        self.gate = nn.Linear(2 * feature_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self._active_skew = None
        self._active_stats = []
        self.last_stats = {}

    def begin_forward(self):
        if self._active_skew is not None:
            raise RuntimeError('view CLS-query router forward is already active')
        self._active_skew = 0.5 * (
            self.raw_generator - self.raw_generator.transpose(0, 1)
        )
        self._active_stats = []

    def forward(self, cls_query, tokens, view_ids, layer_index):
        if self._active_skew is None:
            raise RuntimeError('begin_forward must be called before routing CLS queries')
        if cls_query.ndim != 2 or cls_query.size(1) != self.feature_dim:
            raise ValueError('cls_query must have shape [batch, feature_dim]')
        view_ids = view_ids.to(cls_query.device).long()
        if view_ids.ndim != 1 or view_ids.numel() != cls_query.size(0):
            raise ValueError('view_ids must provide one id per CLS query')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('view_ids must be binary Ground/Aerial labels')

        normalized = self.state_norm(tokens)
        state = torch.cat(
            [normalized[:, 0], normalized[:, 1:].mean(dim=1)], dim=1
        )
        gate = torch.sigmoid(self.gate(state)).squeeze(1)
        view_sign = view_ids.to(cls_query.dtype).mul(2.0).sub(1.0)
        if self.training and self.view_dropout > 0.0:
            keep = torch.rand_like(view_sign).ge(self.view_dropout).to(view_sign.dtype)
            view_sign = view_sign * keep
            dropout_fraction = 1.0 - keep.mean()
        else:
            dropout_fraction = view_sign.new_zeros(())

        tangent = F.linear(cls_query, self._active_skew)
        routed_raw = cls_query + (view_sign * gate).unsqueeze(1) * tangent
        query_norm = cls_query.float().norm(dim=1, keepdim=True).clamp_min(1e-6)
        routed_norm = routed_raw.float().norm(dim=1, keepdim=True).clamp_min(1e-6)
        routed = routed_raw * (query_norm / routed_norm).to(routed_raw.dtype)
        cosine = F.cosine_similarity(cls_query.float(), routed.float(), dim=1)
        angle = torch.acos(cosine.clamp(-1.0, 1.0))
        tangent_relative_norm = (
            tangent.float().norm(dim=1) / query_norm.squeeze(1)
        )
        self._active_stats.append({
            'layer': int(layer_index) + 1,
            'gate': gate.detach().mean(),
            'angular_shift': angle.detach().mean(),
            'tangent_relative_norm': tangent_relative_norm.detach().mean(),
            'view_dropout_fraction': dropout_fraction.detach(),
        })
        return routed

    def end_forward(self):
        if not self._active_stats:
            self.last_stats = {}
        else:
            gates = torch.stack([item['gate'] for item in self._active_stats])
            angles = torch.stack([
                item['angular_shift'] for item in self._active_stats
            ])
            tangent_norms = torch.stack([
                item['tangent_relative_norm'] for item in self._active_stats
            ])
            dropout = torch.stack([
                item['view_dropout_fraction'] for item in self._active_stats
            ])
            self.last_stats = {
                'gate_mean': float(gates.mean()),
                'gate_max': float(gates.max()),
                'angular_shift': float(angles.mean()),
                'tangent_relative_norm': float(tangent_norms.mean()),
                'view_dropout_fraction': float(dropout.mean()),
                'layer_gates': tuple(float(value) for value in gates),
                'layer_angles': tuple(float(value) for value in angles),
            }
        self._active_skew = None
        self._active_stats = []
        return self.last_stats

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class IBN(nn.Module):
    def __init__(self, planes):
        super(IBN, self).__init__()
        half1 = int(planes/2)
        self.half = half1
        half2 = planes - half1
        self.IN = nn.InstanceNorm2d(half1, affine=True)
        self.BN = nn.BatchNorm2d(half2)

    def forward(self, x):
        split = torch.split(x, self.half, 1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        out = torch.cat((out1, out2), 1)
        return out

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SharedPatchReliabilityGate(nn.Module):
    """Predict one observability score per patch with parameters shared by depth.

    The predictor never receives identity-loss gradients.  In the retrieval
    path its detached probabilities add a centered bias only to the CLS query
    row, so patch representations remain full-dimensional and a constant
    prediction is exactly the legacy attention rule.
    """

    def __init__(self, feature_dim, hidden_dim=64, bias_strength=0.50):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError('patch reliability hidden_dim must be positive')
        if bias_strength < 0.0:
            raise ValueError('patch reliability bias_strength must be nonnegative')
        # A local token alone cannot tell whether it belongs to this person.
        # Compare it with the current CLS context through raw, residual,
        # interaction and cosine terms.  The predictor remains scalar-valued;
        # the 768-D retrieval representation is never bottlenecked.
        context_dim = 3 * feature_dim + 1
        self.down = nn.Linear(context_dim, hidden_dim)
        self.up = nn.Linear(hidden_dim, 1)
        self.bias_strength = float(bias_strength)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self._probability_means = []
        self._probability_stds = []
        self._bias_abs_means = []

    def contextual_features(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1] < 2:
            raise ValueError('patch reliability requires CLS plus patch tokens')
        cls_token = tokens[:, :1]
        patch_tokens = tokens[:, 1:]
        cls_context = cls_token.expand_as(patch_tokens)
        cosine = F.cosine_similarity(
            patch_tokens.float(), cls_context.float(), dim=-1
        ).to(patch_tokens.dtype).unsqueeze(-1)
        return torch.cat(
            [
                patch_tokens,
                patch_tokens - cls_context,
                patch_tokens * cls_context,
                cosine,
            ],
            dim=-1,
        )

    def logits(self, tokens):
        context = self.contextual_features(tokens)
        return self.up(F.gelu(self.down(context))).squeeze(-1)

    def begin_forward(self):
        self._probability_means = []
        self._probability_stds = []
        self._bias_abs_means = []

    def detached_attention_bias(self, tokens, scale=1.0):
        with torch.no_grad():
            probabilities = self.logits(tokens.detach()).sigmoid()
            log_probability = probabilities.clamp_min(1e-4).log()
            centered = log_probability - log_probability.mean(dim=1, keepdim=True)
            bias = self.bias_strength * float(scale) * centered
            self._probability_means.append(probabilities.mean())
            self._probability_stds.append(probabilities.std(unbiased=False))
            self._bias_abs_means.append(bias.abs().mean())
        return bias

    def balanced_loss(self, tokens, reliability_target):
        logits = self.logits(tokens.detach())
        occluded = reliability_target.lt(0.5)
        visible = ~occluded
        if not occluded.any() or not visible.any():
            raise RuntimeError('patch reliability target must contain both classes')
        occluded_loss = F.softplus(logits[occluded]).mean()
        visible_loss = F.softplus(-logits[visible]).mean()
        loss = 0.5 * (occluded_loss + visible_loss)
        with torch.no_grad():
            probability = logits.sigmoid()
            stats = {
                'loss': float(loss.detach()),
                'visible_probability': float(probability[visible].mean()),
                'occluded_probability': float(probability[occluded].mean()),
                'target_visible_fraction': float(visible.float().mean()),
            }
        return loss, stats

    def end_forward(self):
        if not self._probability_means:
            return {}
        return {
            'probability_mean': float(torch.stack(self._probability_means).mean()),
            'probability_std': float(torch.stack(self._probability_stds).mean()),
            'attention_bias_abs': float(torch.stack(self._bias_abs_means).mean()),
        }


class CLSInnovationAttentionGate(nn.Module):
    """Let native CLS attention prefer patch content not explained by CLS.

    A shared full-dimensional predictor estimates each normalized patch from
    the current normalized CLS, patch position and Transformer depth.  Its
    reconstruction target is detached.  The predictor output is also detached
    before forming the innovation, so retrieval losses cannot game the
    definition of "already present in CLS".  A small gate reads only scalar
    relations between CLS, patch, prediction and innovation and adds a
    centered bias to the native CLS-to-patch attention row.
    """

    def __init__(
        self,
        feature_dim,
        num_layers,
        num_patches,
        hidden_dim=64,
        bias_strength=0.50,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_layers = int(num_layers)
        self.num_patches = int(num_patches)
        self.bias_strength = float(bias_strength)
        if self.feature_dim <= 0 or self.num_layers <= 0 or self.num_patches <= 0:
            raise ValueError('CLS innovation dimensions must be positive')
        if int(hidden_dim) <= 0:
            raise ValueError('CLS innovation hidden_dim must be positive')
        if self.bias_strength < 0.0:
            raise ValueError('CLS innovation bias_strength must be nonnegative')

        # This is a full 768->768 map, not a low-rank compression.  It is
        # evaluated once per image/layer; position and depth are additive, so
        # the expensive projection is not repeated for all 128 patches.
        self.cls_predictor = nn.Linear(
            self.feature_dim, self.feature_dim, bias=False
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(self.num_patches, self.feature_dim)
        )
        self.depth_embedding = nn.Parameter(
            torch.zeros(self.num_layers, self.feature_dim)
        )
        self.gate_down = nn.Linear(4, int(hidden_dim))
        self.gate_up = nn.Linear(int(hidden_dim), 1)
        nn.init.eye_(self.cls_predictor.weight)
        nn.init.normal_(self.gate_down.weight, std=0.02)
        nn.init.zeros_(self.gate_down.bias)
        nn.init.zeros_(self.gate_up.weight)
        nn.init.zeros_(self.gate_up.bias)
        self._prediction_losses = []
        self._gate_means = []
        self._gate_stds = []
        self._bias_abs_means = []
        self._innovation_norms = []
        self._prediction_cosines = []

    def begin_forward(self):
        self._prediction_losses = []
        self._gate_means = []
        self._gate_stds = []
        self._bias_abs_means = []
        self._innovation_norms = []
        self._prediction_cosines = []

    def attention_bias(self, tokens, layer_index, scale=1.0):
        if tokens.ndim != 3 or tokens.size(1) != self.num_patches + 1:
            raise ValueError(
                'CLS innovation expects CLS plus exactly {} patches'.format(
                    self.num_patches
                )
            )
        layer_index = int(layer_index)
        if not 0 <= layer_index < self.num_layers:
            raise ValueError('CLS innovation layer index is out of range')

        cls_direction = F.normalize(tokens[:, :1].float(), dim=-1)
        patch_directions = F.normalize(tokens[:, 1:].float(), dim=-1)
        predicted = self.cls_predictor(cls_direction.detach().squeeze(1))
        predicted = (
            predicted[:, None, :]
            + self.position_embedding[None]
            + self.depth_embedding[layer_index][None, None]
        )
        predicted_direction = F.normalize(predicted.float(), dim=-1)
        prediction_cosine = F.cosine_similarity(
            predicted_direction, patch_directions.detach(), dim=-1
        )
        prediction_loss = (1.0 - prediction_cosine).mean()

        # Main retrieval gradients reach the gate and current token stream, but
        # not the predictor through this path.  D is trained only by the
        # detached reconstruction loss above.
        innovation = patch_directions - predicted_direction.detach()
        innovation_norm = innovation.norm(dim=-1).clamp_min(1e-6)
        innovation_direction = innovation / innovation_norm.unsqueeze(-1)
        cls_context = cls_direction.expand_as(patch_directions)
        scalar_features = torch.stack(
            (
                innovation_norm,
                (patch_directions * cls_context).sum(dim=-1),
                (patch_directions * predicted_direction.detach()).sum(dim=-1),
                (innovation_direction * cls_context).sum(dim=-1),
            ),
            dim=-1,
        )
        logits = self.gate_up(
            F.gelu(self.gate_down(scalar_features))
        ).squeeze(-1)
        probability = logits.sigmoid()
        log_probability = F.logsigmoid(logits)
        centered = log_probability - log_probability.mean(dim=1, keepdim=True)
        bias = self.bias_strength * float(scale) * centered

        self._prediction_losses.append(prediction_loss)
        self._gate_means.append(probability.detach().mean())
        self._gate_stds.append(probability.detach().std(unbiased=False))
        self._bias_abs_means.append(bias.detach().abs().mean())
        self._innovation_norms.append(innovation_norm.detach().mean())
        self._prediction_cosines.append(prediction_cosine.detach().mean())
        return bias.to(tokens.dtype)

    def end_forward(self, scale=1.0):
        if not self._prediction_losses:
            return None, {}
        prediction_loss = torch.stack(self._prediction_losses).mean()
        stats = {
            'prediction_loss': float(prediction_loss.detach()),
            'prediction_cosine': float(
                torch.stack(self._prediction_cosines).mean()
            ),
            'gate_mean': float(torch.stack(self._gate_means).mean()),
            'gate_std': float(torch.stack(self._gate_stds).mean()),
            'attention_bias_abs': float(
                torch.stack(self._bias_abs_means).mean()
            ),
            'innovation_norm': float(
                torch.stack(self._innovation_norms).mean()
            ),
            'scale': float(scale),
        }
        return prediction_loss, stats


class PatchViewOrthogonalRouter(nn.Module):
    """Use all patch tokens to locate and correct view-sensitive evidence.

    The shared view probe is trained from detached patch tokens, so it locates
    existing Ground/Aerial evidence without encouraging the backbone to encode
    more view information.  Its detached per-patch confidence gates two
    full-rank Cayley maps in the main token stream.  The maps and per-depth
    strengths are optimized only through the downstream retrieval objectives.
    """

    def __init__(self, feature_dim, num_layers, max_strength=1.0):
        super().__init__()
        if feature_dim <= 0 or num_layers <= 0:
            raise ValueError('patch-view router dimensions must be positive')
        if not 0.0 < float(max_strength) <= 1.0:
            raise ValueError('patch-view router max strength must be in (0, 1]')
        self.feature_dim = int(feature_dim)
        self.num_layers = int(num_layers)
        self.max_strength = float(max_strength)
        self.probe_norm = nn.LayerNorm(self.feature_dim)
        self.view_probe = nn.Linear(self.feature_dim, 2)
        self.view_raw = nn.Parameter(
            torch.zeros(2, self.feature_dim, self.feature_dim)
        )
        # A softmax across depth allocates one bounded correction budget.  It
        # prevents the same full-rank map from being applied at unit strength
        # twelve times while still allowing the useful depth to emerge.
        self.layer_strength_logits = nn.Parameter(torch.zeros(self.num_layers))
        nn.init.normal_(self.view_probe.weight, std=0.02)
        nn.init.zeros_(self.view_probe.bias)
        self._matrices = None
        self._losses = []
        self._accuracies = []
        self._gate_means = []
        self._gate_stds = []
        self._strength_means = []
        self._residual_ratios = []

    def _cayley_matrices(self):
        raw = self.view_raw.float()
        skew = 0.5 * (raw - raw.transpose(-1, -2))
        identity = torch.eye(
            self.feature_dim, dtype=skew.dtype, device=skew.device
        ).expand_as(skew)
        return torch.linalg.solve(identity + skew, identity - skew)

    def begin_forward(self):
        self._matrices = self._cayley_matrices()
        self._losses = []
        self._accuracies = []
        self._gate_means = []
        self._gate_stds = []
        self._strength_means = []
        self._residual_ratios = []

    def route(self, tokens, view_ids, layer_index, scale=1.0):
        if self._matrices is None:
            raise RuntimeError('begin_forward must be called before patch routing')
        if tokens.ndim != 3 or tokens.size(1) < 2:
            raise ValueError('patch-view routing requires CLS plus patch tokens')
        if not 0 <= int(layer_index) < self.num_layers:
            raise ValueError('patch-view router layer index is out of range')
        view_ids = view_ids.to(tokens.device).long()
        if view_ids.ndim != 1 or view_ids.numel() != tokens.size(0):
            raise ValueError('patch-view routing requires one view id per sample')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('patch-view routing expects binary Ground/Aerial ids')

        patches = tokens[:, 1:]
        # Remove the per-image common component before the probe.  In
        # particular, this cancels the additive SIE camera embedding at the
        # input and prevents a trivial image-level camera shortcut.  Only the
        # probe sees this detached graph, so its view supervision cannot make
        # the backbone encode more nuisance information.
        probe_input = patches.detach()
        probe_input = probe_input - probe_input.mean(dim=1, keepdim=True)
        probe_logits = self.view_probe(self.probe_norm(probe_input).float())
        patch_targets = view_ids[:, None].expand(-1, patches.size(1))
        if self.training:
            self._losses.append(F.cross_entropy(
                probe_logits.reshape(-1, 2), patch_targets.reshape(-1)
            ))
        with torch.no_grad():
            probabilities = probe_logits.softmax(dim=-1)
            gate = probabilities.gather(
                2, patch_targets.unsqueeze(-1)
            ).squeeze(-1)
            self._accuracies.append(
                probe_logits.argmax(dim=-1).eq(patch_targets).float().mean()
            )
            self._gate_means.append(gate.mean())
            self._gate_stds.append(gate.std(unbiased=False))

        matrix = self._matrices.index_select(0, view_ids)
        canonical = torch.bmm(
            patches.float(), matrix.transpose(1, 2)
        ).to(patches.dtype)
        layer_strength = self.max_strength * torch.softmax(
            self.layer_strength_logits, dim=0
        )[int(layer_index)]
        strength = float(scale) * layer_strength * gate.to(patches.dtype)
        routed = patches + strength.unsqueeze(-1) * (canonical - patches)
        output = torch.cat([tokens[:, :1], routed], dim=1)

        with torch.no_grad():
            residual_ratio = (
                (routed - patches).float().norm(dim=-1)
                / patches.float().norm(dim=-1).clamp_min(1e-6)
            )
            self._strength_means.append(strength.float().mean())
            self._residual_ratios.append(residual_ratio.mean())
        return output

    def end_forward(self, scale=1.0):
        if self._matrices is None:
            raise RuntimeError('patch-view router forward was not started')
        zero = self.view_raw.sum() * 0.0
        loss = torch.stack(self._losses).mean() if self._losses else zero
        identity = torch.eye(
            self.feature_dim,
            dtype=self._matrices.dtype,
            device=self._matrices.device,
        )
        displacement = (
            (self._matrices.detach() - identity).norm(dim=(-2, -1))
            / identity.norm()
        ).mean()
        layer_strengths = self.max_strength * torch.softmax(
            self.layer_strength_logits.detach(), dim=0
        )
        stats = {
            'loss': float(loss.detach()),
            'view_accuracy': float(torch.stack(self._accuracies).mean()),
            'gate_mean': float(torch.stack(self._gate_means).mean()),
            'gate_std': float(torch.stack(self._gate_stds).mean()),
            'strength_mean': float(torch.stack(self._strength_means).mean()),
            'residual_ratio': float(torch.stack(self._residual_ratios).mean()),
            'layer_strength_mean': float(layer_strengths.mean()),
            'layer_strength_max': float(layer_strengths.max()),
            'map_displacement': float(displacement),
            'scale': float(scale),
        }
        self._matrices = None
        return loss, stats


class ProgressiveViewCoordinateAttention(nn.Module):
    """Camera-conditioned 2-D coordinate fields that bias native attention.

    The module never resamples or rotates feature channels.  Every block predicts
    a bounded, spatially smoothed displacement of the patch grid from the current
    token state and camera metadata.  Only the *change* from the original grid is
    converted into attention logits, so zero layer strengths reproduce the
    pretrained Transformer exactly while still receiving a first-step gradient.
    """

    def __init__(
        self,
        feature_dim,
        num_layers,
        num_heads,
        grid_size,
        num_cameras=7,
        hidden_dim=64,
        max_offset=0.20,
        max_attention_bias=0.50,
        ground_reference_weight=1.0,
        layer_tangent_scale=0.01,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.grid_h, self.grid_w = (int(value) for value in grid_size)
        self.num_patches = self.grid_h * self.grid_w
        self.num_cameras = int(num_cameras)
        self.hidden_dim = int(hidden_dim)
        self.max_offset = float(max_offset)
        self.max_attention_bias = float(max_attention_bias)
        self.ground_reference_weight = float(ground_reference_weight)
        self.layer_tangent_scale = float(layer_tangent_scale)
        if self.num_layers <= 0 or self.num_heads <= 0:
            raise ValueError('PVCA requires positive layer and head counts')
        if self.grid_h <= 1 or self.grid_w <= 1:
            raise ValueError('PVCA requires a two-dimensional patch grid')
        if self.num_cameras <= 0 or self.hidden_dim <= 0:
            raise ValueError('PVCA camera and hidden dimensions must be positive')
        if not 0.0 < self.max_offset <= 1.0:
            raise ValueError('PVCA max offset must be in (0, 1]')
        if not 0.0 < self.max_attention_bias <= 2.0:
            raise ValueError('PVCA max attention bias must be in (0, 2]')
        if self.ground_reference_weight < 0.0:
            raise ValueError('PVCA ground-reference weight must be non-negative')
        if not 0.0 < self.layer_tangent_scale <= 1.0:
            raise ValueError('PVCA layer tangent scale must be in (0, 1]')

        y_axis = torch.linspace(-1.0, 1.0, self.grid_h)
        x_axis = torch.linspace(-1.0, 1.0, self.grid_w)
        grid_y, grid_x = torch.meshgrid(y_axis, x_axis, indexing='ij')
        base_coordinates = torch.stack((grid_x, grid_y), dim=-1).reshape(-1, 2)
        self.register_buffer('base_coordinates', base_coordinates, persistent=True)
        base_dx = base_coordinates[:, None, 0] - base_coordinates[None, :, 0]
        base_dy = base_coordinates[:, None, 1] - base_coordinates[None, :, 1]
        self.register_buffer(
            'base_pair_basis',
            torch.stack((base_dx.square(), base_dy.square(), base_dx * base_dy), dim=-1),
            persistent=False,
        )
        base_x, base_y = base_coordinates.unbind(dim=-1)
        self.register_buffer(
            'base_cls_basis',
            torch.stack(
                (base_x, base_y, base_x.square(), base_y.square(), base_x * base_y),
                dim=-1,
            ),
            persistent=False,
        )

        self.token_norm = nn.LayerNorm(self.feature_dim)
        self.patch_projection = nn.Linear(
            self.feature_dim, self.hidden_dim, bias=False
        )
        self.summary_projection = nn.Linear(
            self.feature_dim, self.hidden_dim, bias=False
        )
        self.camera_embedding = nn.Embedding(self.num_cameras, self.hidden_dim)
        self.view_embedding = nn.Embedding(2, self.hidden_dim)
        self.layer_embedding = nn.Parameter(
            torch.empty(self.num_layers, self.hidden_dim)
        )
        self.offset_projection = nn.Linear(self.hidden_dim, 2, bias=False)
        # Independent strengths avoid a layer-selection bottleneck.  Their exact
        # zero initialization also makes the initial attention path identical.
        self.layer_strength = nn.Parameter(torch.zeros(self.num_layers))
        self.pair_coefficients = nn.Parameter(
            torch.empty(self.num_layers, self.num_heads, 3)
        )
        self.cls_coefficients = nn.Parameter(
            torch.empty(self.num_layers, self.num_heads, 5)
        )

        for module in (self.patch_projection, self.summary_projection, self.offset_projection):
            nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.camera_embedding.weight, std=0.02)
        nn.init.normal_(self.view_embedding.weight, std=0.02)
        nn.init.normal_(self.layer_embedding, std=0.02)
        nn.init.normal_(self.pair_coefficients, std=0.02)
        nn.init.normal_(self.cls_coefficients, std=0.02)

        self._regularizers = None
        self._offset_rms = None
        self._offset_max = None
        self._bias_abs = None
        self.last_stats = {}

    def begin_forward(self):
        if self._regularizers is not None:
            raise RuntimeError('PVCA forward is already active')
        self._regularizers = []
        self._offset_rms = []
        self._offset_max = []
        self._bias_abs = []

    def _smooth_offsets(self, offsets):
        offset_grid = offsets.transpose(1, 2).reshape(
            offsets.size(0), 2, self.grid_h, self.grid_w
        )
        local_average = F.avg_pool2d(
            offset_grid,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )
        smoothed = 0.5 * offset_grid + 0.5 * local_average
        return smoothed.flatten(2).transpose(1, 2), smoothed

    def attention_bias(
        self,
        tokens,
        camera_ids,
        view_ids,
        layer_index,
        scale=1.0,
    ):
        if self._regularizers is None:
            raise RuntimeError('begin_forward must be called before PVCA attention')
        layer_index = int(layer_index)
        if not 0 <= layer_index < self.num_layers:
            raise ValueError('PVCA layer index is out of range')
        if tokens.ndim != 3 or tokens.size(1) != self.num_patches + 1:
            raise ValueError(
                'PVCA token sequence must contain CLS plus the configured patch grid'
            )
        camera_ids = camera_ids.to(tokens.device).long()
        view_ids = view_ids.to(tokens.device).long()
        if camera_ids.ndim != 1 or camera_ids.numel() != tokens.size(0):
            raise ValueError('PVCA requires one camera id per sample')
        if view_ids.ndim != 1 or view_ids.numel() != tokens.size(0):
            raise ValueError('PVCA requires one Ground/Aerial id per sample')
        if camera_ids.min() < 0 or camera_ids.max() >= self.num_cameras:
            raise ValueError('PVCA camera id is outside the configured range')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('PVCA view ids must be binary Ground/Aerial labels')

        normalized = self.token_norm(tokens)
        patches = normalized[:, 1:]
        summary = normalized[:, 0] + patches.mean(dim=1)
        state = self.patch_projection(patches)
        state = state + self.summary_projection(summary).unsqueeze(1)
        state = state + self.camera_embedding(camera_ids).unsqueeze(1)
        state = state + self.view_embedding(view_ids).unsqueeze(1)
        state = state + self.layer_embedding[layer_index].view(1, 1, -1)
        raw_offsets = torch.tanh(self.offset_projection(F.gelu(state)))
        raw_offsets, offset_grid = self._smooth_offsets(raw_offsets)
        layer_strength = (
            self.max_offset
            * float(scale)
            * torch.tanh(
                self.layer_strength[layer_index] / self.layer_tangent_scale
            )
        )
        offsets = layer_strength.to(raw_offsets.dtype) * raw_offsets
        offset_grid = layer_strength.to(offset_grid.dtype) * offset_grid
        coordinates = self.base_coordinates.to(offsets.dtype).unsqueeze(0) + offsets

        coord_x, coord_y = coordinates.unbind(dim=-1)
        dx = coord_x[:, :, None] - coord_x[:, None, :]
        dy = coord_y[:, :, None] - coord_y[:, None, :]
        pair_basis = torch.stack((dx.square(), dy.square(), dx * dy), dim=-1)
        pair_change = pair_basis - self.base_pair_basis.to(pair_basis.dtype)
        raw_pair_bias = torch.einsum(
            'bijn,hn->bhij', pair_change, self.pair_coefficients[layer_index]
        )

        cls_basis = torch.stack(
            (coord_x, coord_y, coord_x.square(), coord_y.square(), coord_x * coord_y),
            dim=-1,
        )
        cls_change = cls_basis - self.base_cls_basis.to(cls_basis.dtype)
        raw_cls_bias = torch.einsum(
            'bin,hn->bhi', cls_change, self.cls_coefficients[layer_index]
        )
        pair_bias = self.max_attention_bias * torch.tanh(
            raw_pair_bias / self.max_attention_bias
        )
        cls_bias = self.max_attention_bias * torch.tanh(
            raw_cls_bias / self.max_attention_bias
        )

        magnitude = offsets.float().square().mean()
        horizontal = (
            offset_grid[:, :, :, 1:] - offset_grid[:, :, :, :-1]
        ).float().square().mean()
        vertical = (
            offset_grid[:, :, 1:, :] - offset_grid[:, :, :-1, :]
        ).float().square().mean()
        ground_mask = view_ids.eq(0)
        ground_magnitude = (
            offsets[ground_mask].float().square().mean()
            if ground_mask.any()
            else magnitude * 0.0
        )
        regularizer = (
            magnitude
            + 0.5 * (horizontal + vertical)
            + self.ground_reference_weight * ground_magnitude
        )
        self._regularizers.append(regularizer)
        with torch.no_grad():
            offset_norm = offsets.float().norm(dim=-1)
            self._offset_rms.append(offsets.float().square().sum(dim=-1).mean().sqrt())
            self._offset_max.append(offset_norm.max())
            self._bias_abs.append(
                0.5 * (pair_bias.float().abs().mean() + cls_bias.float().abs().mean())
            )
        return pair_bias, cls_bias

    def end_forward(self):
        if self._regularizers is None or not self._regularizers:
            raise RuntimeError('PVCA forward did not visit any Transformer block')
        regularizer = torch.stack(self._regularizers).mean()
        strengths = self.max_offset * torch.tanh(
            self.layer_strength.detach() / self.layer_tangent_scale
        )
        stats = {
            'regularizer': float(regularizer.detach()),
            'offset_rms': float(torch.stack(self._offset_rms).mean()),
            'offset_max': float(torch.stack(self._offset_max).max()),
            'attention_bias_abs': float(torch.stack(self._bias_abs).mean()),
            'layer_strength_abs_mean': float(strengths.abs().mean()),
            'layer_strengths': tuple(float(value) for value in strengths),
            'active_layers': int(strengths.abs().gt(1e-4).sum()),
        }
        self.last_stats = stats
        self._regularizers = None
        self._offset_rms = None
        self._offset_max = None
        self._bias_abs = None
        return regularizer, stats


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x,
        cls_query_router=None,
        view_ids=None,
        layer_index=None,
        patch_reliability_gate=None,
        patch_reliability_scale=1.0,
        cls_innovation_gate=None,
        cls_innovation_scale=1.0,
        coordinate_attention=None,
        camera_ids=None,
        coordinate_attention_scale=1.0,
    ):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)
        if cls_query_router is not None:
            cls_query = q[:, :, 0].reshape(B, C)
            cls_query = cls_query_router(
                cls_query, x, view_ids, layer_index
            ).reshape(B, self.num_heads, C // self.num_heads)
            q = torch.cat([cls_query.unsqueeze(2), q[:, :, 1:]], dim=2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if patch_reliability_gate is not None and N > 1:
            reliability_bias = patch_reliability_gate.detached_attention_bias(
                x, scale=patch_reliability_scale
            )
            attn[:, :, 0, 1:] = attn[:, :, 0, 1:] + reliability_bias.unsqueeze(1)
        if cls_innovation_gate is not None and N > 1:
            innovation_bias = cls_innovation_gate.attention_bias(
                x, layer_index, scale=cls_innovation_scale
            )
            attn[:, :, 0, 1:] = (
                attn[:, :, 0, 1:] + innovation_bias.unsqueeze(1)
            )
        if coordinate_attention is not None and N > 1:
            pair_bias, cls_bias = coordinate_attention.attention_bias(
                x,
                camera_ids,
                view_ids,
                layer_index,
                scale=coordinate_attention_scale,
            )
            attn[:, :, 1:, 1:] = attn[:, :, 1:, 1:] + pair_bias
            attn[:, :, 0, 1:] = attn[:, :, 0, 1:] + cls_bias
            attn[:, :, 1:, 0] = attn[:, :, 1:, 0] + cls_bias
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ProgressiveViewResidualOrthogonalTransport(nn.Module):
    """Transport native CLS increments along one shared orthogonal trajectory.

    Blocks after the semantic boundary keep their ordinary patch-token update.
    Only the native CLS increment is rotated.  Ground and Aerial use inverse
    Cayley maps, and the tangent magnitude increases linearly across depth.
    This preserves every residual norm and starts as the exact identity.
    """

    def __init__(self, feature_dim, start_layer=9, end_layer=12):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)
        if not 1 <= self.start_layer <= self.end_layer:
            raise ValueError('invalid progressive residual transport layers')
        self.num_layers = self.end_layer - self.start_layer + 1
        # One full-rank generator defines a single coherent view-transport
        # trajectory.  Per-layer independent maps would turn this into four
        # unrelated corrections and substantially increase overfitting risk.
        self.raw_generator = nn.Parameter(
            torch.zeros(self.feature_dim, self.feature_dim)
        )
        self._matrices = None
        self.loss_native_residuals = ()
        self.loss_transported_residuals = ()
        self._native_residuals = []
        self._transported_loss_residuals = []
        self._norm_errors = []
        self._angular_shifts = []
        self._adjustment_ratios = []
        self.last_stats = {}

    def begin_forward(self, scale=1.0):
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError('progressive residual transport scale must be in [0, 1]')
        raw = self.raw_generator.float()
        skew = 0.5 * (raw - raw.transpose(0, 1))
        identity = torch.eye(
            self.feature_dim, dtype=skew.dtype, device=skew.device
        )
        matrices = []
        for position in range(self.num_layers):
            progress = float(position + 1) / float(self.num_layers)
            tangent = scale * progress * skew
            aerial = torch.linalg.solve(identity + tangent, identity - tangent)
            ground = aerial.transpose(0, 1)
            matrices.append(torch.stack((ground, aerial), dim=0))
        self._matrices = tuple(matrices)
        self._native_residuals = []
        self._transported_loss_residuals = []
        self._norm_errors = []
        self._angular_shifts = []
        self._adjustment_ratios = []

    def route(self, before_tokens, ordinary_after_tokens, view_ids, block_index):
        if self._matrices is None:
            raise RuntimeError('begin_forward must precede residual transport')
        block_index = int(block_index)
        if block_index < self.start_layer or block_index > self.end_layer:
            return ordinary_after_tokens
        if view_ids is None:
            raise ValueError('progressive residual transport requires view ids')
        view_ids = view_ids.to(ordinary_after_tokens.device).long()
        if view_ids.ndim != 1 or view_ids.numel() != ordinary_after_tokens.size(0):
            raise ValueError('one binary view id is required per sample')
        if view_ids.min() < 0 or view_ids.max() > 1:
            raise ValueError('view ids must encode Ground=0 and Aerial=1')

        position = block_index - self.start_layer
        matrices = self._matrices[position].index_select(0, view_ids)
        before_cls = before_tokens[:, 0]
        ordinary_after_cls = ordinary_after_tokens[:, 0]
        native = ordinary_after_cls - before_cls
        # AMP would otherwise execute this matrix product in fp16.  The
        # learned Cayley matrix is orthogonal in fp32, so keep the actual
        # transport in fp32 as well and cast only the returned CLS update.
        # This makes the norm-preservation guarantee true in the training
        # computation, not merely for the stored matrix.
        with torch.cuda.amp.autocast(enabled=False):
            transported_float = torch.bmm(
                native.float().unsqueeze(1), matrices.transpose(1, 2)
            ).squeeze(1)
        transported = transported_float.to(native.dtype)
        adjustment = transported - native
        # Adding only the adjustment makes zero-generator initialization
        # bitwise identical to the unmodified Transformer path.
        routed_cls = ordinary_after_cls + adjustment
        output = torch.cat(
            (routed_cls.unsqueeze(1), ordinary_after_tokens[:, 1:]), dim=1
        )

        detached_native = native.detach().float()
        with torch.cuda.amp.autocast(enabled=False):
            detached_transported = torch.bmm(
                detached_native.unsqueeze(1), matrices.transpose(1, 2)
            ).squeeze(1)
        self._native_residuals.append(detached_native)
        self._transported_loss_residuals.append(detached_transported)
        with torch.no_grad():
            native_norm_raw = detached_native.norm(dim=1)
            native_norm = native_norm_raw.clamp_min(1e-6)
            transported_norm = detached_transported.norm(dim=1)
            cosine = F.cosine_similarity(
                detached_native, detached_transported, dim=1, eps=1e-6
            ).clamp(-1.0, 1.0)
            self._norm_errors.append(
                (
                    (transported_norm - native_norm_raw).abs()
                    / native_norm
                ).mean()
            )
            self._angular_shifts.append(torch.acos(cosine).mean())
            self._adjustment_ratios.append(
                (detached_transported - detached_native)
                .norm(dim=1).div(native_norm).mean()
            )
        return output

    def end_forward(self, scale=1.0):
        if self._matrices is None:
            raise RuntimeError('residual transport forward was not started')
        if len(self._native_residuals) != self.num_layers:
            raise RuntimeError('not every configured residual layer was visited')
        self.loss_native_residuals = tuple(self._native_residuals)
        self.loss_transported_residuals = tuple(
            self._transported_loss_residuals
        )
        identity = torch.eye(
            self.feature_dim,
            dtype=self._matrices[-1].dtype,
            device=self._matrices[-1].device,
        )
        final_aerial = self._matrices[-1][1]
        displacement = (final_aerial.detach() - identity).norm() / identity.norm()
        self.last_stats = {
            'scale': float(scale),
            'map_displacement': float(displacement),
            'norm_relative_error': float(torch.stack(self._norm_errors).mean()),
            'angular_shift': float(torch.stack(self._angular_shifts).mean()),
            'adjustment_ratio': float(
                torch.stack(self._adjustment_ratios).mean()
            ),
            'per_layer_angular_shift': tuple(
                float(value) for value in self._angular_shifts
            ),
            'per_layer_adjustment_ratio': tuple(
                float(value) for value in self._adjustment_ratios
            ),
        }
        self._matrices = None
        return self.last_stats


class TransitionResidualGate(nn.Module):
    """Boundedly modulate the native CLS residual of one Transformer block."""

    def __init__(self, feature_dim, max_modulation=0.10):
        super().__init__()
        if not 0.0 < max_modulation <= 1.0:
            raise ValueError('max_modulation must be in (0, 1]')
        self.norm = nn.LayerNorm(feature_dim)
        self.projection = nn.Linear(feature_dim, feature_dim)
        self.max_modulation = float(max_modulation)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.last_stats = {}

    def forward(self, before_tokens, ordinary_after_tokens, scale=1.0):
        before_cls = before_tokens[:, 0]
        ordinary_after_cls = ordinary_after_tokens[:, 0]
        native_residual = ordinary_after_cls - before_cls
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError('transition residual gate scale must be in [0, 1]')
        modulation = scale * self.max_modulation * torch.tanh(
            self.projection(self.norm(before_cls))
        )
        adjustment = modulation * native_residual
        gated_residual = native_residual + adjustment
        # This formulation is bitwise identical to the ordinary block at the
        # zero initialization; no subtract-then-add roundoff enters the CLS.
        gated_cls = ordinary_after_cls + adjustment
        output = torch.cat(
            (gated_cls.unsqueeze(1), ordinary_after_tokens[:, 1:]), dim=1
        )
        with torch.no_grad():
            native_norm = native_residual.float().norm(dim=1).clamp_min(1e-12)
            adjustment = adjustment.float()
            self.last_stats = {
                'modulation_mean': float(modulation.float().mean()),
                'modulation_abs_mean': float(modulation.float().abs().mean()),
                'modulation_max_abs': float(modulation.float().abs().max()),
                'relative_residual_adjustment': float(
                    adjustment.norm(dim=1).div(native_norm).mean()
                ),
                'scale': scale,
            }
        return output


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(
        self,
        x,
        cls_query_router=None,
        view_ids=None,
        layer_index=None,
        patch_reliability_gate=None,
        patch_reliability_scale=1.0,
        cls_innovation_gate=None,
        cls_innovation_scale=1.0,
        coordinate_attention=None,
        camera_ids=None,
        coordinate_attention_scale=1.0,
    ):
        x = x + self.drop_path(self.attn(
            self.norm1(x), cls_query_router, view_ids, layer_index,
            patch_reliability_gate, patch_reliability_scale,
            cls_innovation_gate, cls_innovation_scale,
            coordinate_attention, camera_ids, coordinate_attention_scale,
        ))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding with overlapping patches
    """
    def __init__(self, img_size=224, patch_size=16, stride_size=20, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride_size_tuple = to_2tuple(stride_size)
        self.num_x = (img_size[1] - patch_size[1]) // stride_size_tuple[1] + 1
        self.num_y = (img_size[0] - patch_size[0]) // stride_size_tuple[0] + 1
        print('using stride: {}, and patch number is num_y{} * num_x{}'.format(stride_size, self.num_y, self.num_x))
        num_patches = self.num_x * self.num_y
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride_size)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.InstanceNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        B, C, H, W = x.shape

        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)

        x = x.flatten(2).transpose(1, 2) # [64, 8, 768]
        return x

class PatchEmbed_ICS(nn.Module):
    """ Image to Patch Embedding with ICS
    """
    def __init__(self, img_size=224, patch_size=16, stride_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride_size_tuple = to_2tuple(stride_size)
        self.num_x = (img_size[1] - patch_size[1]) // stride_size_tuple[1] + 1
        self.num_y = (img_size[0] - patch_size[0]) // stride_size_tuple[0] + 1
        print('using stride: {}, and patch number is num_y{} * num_x{}'.format(stride_size, self.num_y, self.num_x))
        self.num_patches = self.num_x * self.num_y
        self.img_size = img_size
        self.patch_size = patch_size


        hidden_dim = 64
        stem_stride = 2
        stride_size = patch_size = patch_size[0] // stem_stride
        self.conv = nn.Sequential(
            nn.Conv2d(in_chans, hidden_dim, kernel_size=7, stride=stem_stride, padding=3,bias=False),
            IBN(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1,padding=1,bias=False),
            IBN(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1,padding=1,bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        in_chans = hidden_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2) # [64, 8, 768]
        return x


class TransReID(nn.Module):
    """ Transformer-based Object Re-Identification
    """
    def __init__(self, img_size=224, patch_size=16, stride_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0., camera=0, view=0,
                 drop_path_rate=0., ics_embedding=False, norm_layer=nn.LayerNorm, local_feature=False, sie_xishu=1.0, hw_ratio=1):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.local_feature = local_feature
        if ics_embedding:
            self.patch_embed = PatchEmbed_ICS(
                img_size=img_size, patch_size=patch_size, stride_size=stride_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, stride_size=stride_size, in_chans=in_chans, embed_dim=embed_dim)

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cam_num = camera
        self.view_num = view
        self.sie_xishu = sie_xishu
        self.hw_ratio = hw_ratio
        # Initialize SIE Embedding
        if camera > 1 and view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera * view, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=.02)
            print('camera number is : {} and viewpoint number is : {}'.format(camera, view))
            print('using SIE_Lambda is : {}'.format(sie_xishu))
        elif camera > 1:
            self.sie_embed = nn.Parameter(torch.zeros(camera, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=.02)
            print('camera number is : {}'.format(camera))
            print('using SIE_Lambda is : {}'.format(sie_xishu))
        elif view > 1:
            self.sie_embed = nn.Parameter(torch.zeros(view, 1, embed_dim))
            trunc_normal_(self.sie_embed, std=.02)
            print('viewpoint number is : {}'.format(view))
            print('using SIE_Lambda is : {}'.format(sie_xishu))

        self.pos_drop = nn.Dropout(p=drop_rate)
        self.patch_reliability_enabled = False
        self.patch_reliability_gate = None
        self.patch_reliability_scale = 1.0
        self.last_patch_reliability_stats = {}
        self.cls_innovation_attention_enabled = False
        self.cls_innovation_attention_gate = None
        self.cls_innovation_attention_scale = 1.0
        self.last_cls_innovation_prediction_loss = None
        self.last_cls_innovation_attention_stats = {}
        self.patch_view_router_enabled = False
        self.patch_view_router = None
        self.patch_view_router_scale = 1.0
        self.last_patch_view_router_loss = None
        self.last_patch_view_router_stats = {}
        self.progressive_view_coordinate_attention_enabled = False
        self.progressive_view_coordinate_attention = None
        self.progressive_view_coordinate_attention_scale = 1.0
        self.last_progressive_view_coordinate_loss = None
        self.last_progressive_view_coordinate_stats = {}
        self.view_orthogonal_token_enabled = False
        self.view_orthogonal_token_stop_gradient = True
        self.view_orthogonal_token = None
        self.view_orthogonal_pos_embed = None
        self.last_view_orthogonal_token_stats = {}
        self.cross_view_evidence_token_enabled = False
        self.cross_view_evidence_token = None
        self.cross_view_evidence_pos_embed = None
        self.last_cross_view_evidence_token_stats = {}
        self.progressive_view_residual_transport_enabled = False
        self.progressive_view_residual_transport = None
        self.progressive_view_residual_transport_scale = 1.0
        self.last_progressive_view_residual_transport_stats = {}
        self.transition_residual_gate_enabled = False
        self.transition_residual_gate_boundary_layer = 8
        self.transition_residual_gate = None
        self.transition_residual_gate_scale = 1.0
        self.last_transition_residual_gate_stats = {}
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim)

        # Classifier head
        self.fc = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embed, std=.02)

        self.apply(self._init_weights)

    def configure_progressive_view_residual_transport(
        self, enabled=False, start_layer=9, end_layer=12
    ):
        """Rotate native tail CLS increments with inverse Ground/Aerial maps."""
        self.progressive_view_residual_transport_enabled = bool(enabled)
        self.progressive_view_residual_transport_scale = 1.0
        self.last_progressive_view_residual_transport_stats = {}
        if not self.progressive_view_residual_transport_enabled:
            self.progressive_view_residual_transport = None
            return
        if not 1 <= int(start_layer) <= int(end_layer) <= len(self.blocks):
            raise ValueError(
                'progressive residual transport layers must lie inside the ViT'
            )
        self.progressive_view_residual_transport = (
            ProgressiveViewResidualOrthogonalTransport(
                feature_dim=self.embed_dim,
                start_layer=start_layer,
                end_layer=end_layer,
            )
        )

    def _begin_progressive_view_residual_transport(self, view_ids):
        if not self.progressive_view_residual_transport_enabled:
            return None
        if view_ids is None:
            raise ValueError('progressive residual transport requires view ids')
        self.progressive_view_residual_transport.begin_forward(
            self.progressive_view_residual_transport_scale
        )
        return self.progressive_view_residual_transport

    def _finish_progressive_view_residual_transport(self, transport):
        if transport is None:
            return
        self.last_progressive_view_residual_transport_stats = (
            transport.end_forward(self.progressive_view_residual_transport_scale)
        )

    def configure_transition_residual_gate(
        self, enabled=False, boundary_layer=8, max_modulation=0.10
    ):
        """Attach the gate to the first block after a semantic boundary."""
        self.transition_residual_gate_enabled = bool(enabled)
        self.transition_residual_gate_boundary_layer = int(boundary_layer)
        self.last_transition_residual_gate_stats = {}
        if not self.transition_residual_gate_enabled:
            self.transition_residual_gate = None
            return
        if not 1 <= self.transition_residual_gate_boundary_layer < len(self.blocks):
            raise ValueError(
                'transition residual boundary must leave at least one later block'
            )
        self.transition_residual_gate = TransitionResidualGate(
            feature_dim=self.embed_dim,
            max_modulation=max_modulation,
        )

    def _apply_transition_residual_gate(self, block_index, before, after):
        if (
            self.transition_residual_gate_enabled
            and block_index == self.transition_residual_gate_boundary_layer + 1
        ):
            after = self.transition_residual_gate(
                before, after, scale=self.transition_residual_gate_scale
            )
            self.last_transition_residual_gate_stats = dict(
                self.transition_residual_gate.last_stats
            )
        return after

    def configure_patch_view_router(self, enabled=False, max_strength=1.0):
        """Attach one full-dimensional patch-view router across all blocks."""
        self.patch_view_router_enabled = bool(enabled)
        self.patch_view_router_scale = 1.0
        self.last_patch_view_router_loss = None
        self.last_patch_view_router_stats = {}
        if not self.patch_view_router_enabled:
            self.patch_view_router = None
            return
        self.patch_view_router = PatchViewOrthogonalRouter(
            feature_dim=self.embed_dim,
            num_layers=len(self.blocks),
            max_strength=max_strength,
        )

    def configure_progressive_view_coordinate_attention(
        self,
        enabled=False,
        num_cameras=7,
        hidden_dim=64,
        max_offset=0.20,
        max_attention_bias=0.50,
        ground_reference_weight=1.0,
        layer_tangent_scale=0.01,
    ):
        """Attach one camera-conditioned coordinate field to every ViT block."""
        self.progressive_view_coordinate_attention_enabled = bool(enabled)
        self.progressive_view_coordinate_attention_scale = 1.0
        self.last_progressive_view_coordinate_loss = None
        self.last_progressive_view_coordinate_stats = {}
        if not self.progressive_view_coordinate_attention_enabled:
            self.progressive_view_coordinate_attention = None
            return
        self.progressive_view_coordinate_attention = (
            ProgressiveViewCoordinateAttention(
                feature_dim=self.embed_dim,
                num_layers=len(self.blocks),
                num_heads=self.blocks[0].attn.num_heads,
                grid_size=(self.patch_embed.num_y, self.patch_embed.num_x),
                num_cameras=num_cameras,
                hidden_dim=hidden_dim,
                max_offset=max_offset,
                max_attention_bias=max_attention_bias,
                ground_reference_weight=ground_reference_weight,
                layer_tangent_scale=layer_tangent_scale,
            )
        )

    def configure_progressive_view_sidecar(
        self,
        enabled=False,
        num_tokens=4,
        rank=16,
        max_relative_norm=0.05,
    ):
        """Attach a shared recurrent semantic sidecar across all ViT blocks.

        The sidecar reads patch tokens after every block but never writes into
        the block-to-block token stream.  Its only forward influence is one
        zero-initialized, norm-bounded residual on the final CLS feature.
        """
        self.progressive_view_sidecar_enabled = bool(enabled)
        self.last_progressive_view_sidecar_stats = {}
        if not self.progressive_view_sidecar_enabled:
            self.progressive_view_sidecar = None
            return
        self.progressive_view_sidecar = ProgressiveViewSemanticSidecar(
            feature_dim=self.embed_dim,
            num_layers=len(self.blocks),
            num_tokens=num_tokens,
            rank=rank,
            max_relative_norm=max_relative_norm,
        )

    def configure_view_cls_query_routing(
        self,
        enabled=False,
        view_dropout=0.20,
    ):
        """Attach one full-rank CLS-query router shared by every ViT block."""
        self.view_cls_query_routing_enabled = bool(enabled)
        self.last_view_cls_query_routing_stats = {}
        if not self.view_cls_query_routing_enabled:
            self.view_cls_query_router = None
            return
        self.view_cls_query_router = FullRankViewCLSQueryRouter(
            feature_dim=self.embed_dim,
            view_dropout=view_dropout,
        )

    def configure_patch_reliability(
        self,
        enabled=False,
        hidden_dim=64,
        bias_strength=0.50,
        min_occluded_fraction=0.08,
        max_occluded_fraction=0.25,
    ):
        """Attach one reliability predictor shared by every Transformer block."""
        self.patch_reliability_enabled = bool(enabled)
        self.patch_reliability_scale = 1.0
        self.last_patch_reliability_stats = {}
        self.patch_reliability_min_occluded_fraction = float(
            min_occluded_fraction
        )
        self.patch_reliability_max_occluded_fraction = float(
            max_occluded_fraction
        )
        if not (
            0.0 < self.patch_reliability_min_occluded_fraction
            <= self.patch_reliability_max_occluded_fraction
            < 1.0
        ):
            raise ValueError(
                'patch reliability occluded fractions must satisfy 0 < min <= max < 1'
            )
        if not self.patch_reliability_enabled:
            self.patch_reliability_gate = None
            return
        self.patch_reliability_gate = SharedPatchReliabilityGate(
            feature_dim=self.embed_dim,
            hidden_dim=int(hidden_dim),
            bias_strength=float(bias_strength),
        )

    def configure_cls_innovation_attention(
        self,
        enabled=False,
        hidden_dim=64,
        bias_strength=0.50,
    ):
        """Attach the shared full-depth CLS-missing-information gate."""
        self.cls_innovation_attention_enabled = bool(enabled)
        self.cls_innovation_attention_scale = 1.0
        self.last_cls_innovation_prediction_loss = None
        self.last_cls_innovation_attention_stats = {}
        if not self.cls_innovation_attention_enabled:
            self.cls_innovation_attention_gate = None
            return
        self.cls_innovation_attention_gate = CLSInnovationAttentionGate(
            feature_dim=self.embed_dim,
            num_layers=len(self.blocks),
            num_patches=self.patch_embed.num_patches,
            hidden_dim=int(hidden_dim),
            bias_strength=float(bias_strength),
        )

    def _patch_mix_degradation(self, images):
        """Replace one patch-aligned rectangle with content from another sample."""
        batch_size, _, height, width = images.shape
        grid_h = int(self.patch_embed.num_y)
        grid_w = int(self.patch_embed.num_x)
        if height % grid_h or width % grid_w:
            raise ValueError('patch reliability requires an integer input/grid ratio')
        cell_h = height // grid_h
        cell_w = width // grid_w
        target = torch.ones(
            batch_size, grid_h, grid_w, device=images.device, dtype=images.dtype
        )
        degraded = images.detach().clone()
        source = images.detach().roll(1, dims=0)
        random_values = torch.rand(batch_size, 4)
        min_fraction = self.patch_reliability_min_occluded_fraction
        max_fraction = self.patch_reliability_max_occluded_fraction
        for sample_index in range(batch_size):
            fraction = min_fraction + (
                max_fraction - min_fraction
            ) * float(random_values[sample_index, 0])
            area = max(1.0, fraction * grid_h * grid_w)
            aspect = math.exp(
                math.log(0.5)
                + float(random_values[sample_index, 1]) * math.log(4.0)
            )
            block_h = max(1, min(grid_h, int(round(math.sqrt(area * aspect)))))
            block_w = max(1, min(grid_w, int(round(math.sqrt(area / aspect)))))
            top = int(float(random_values[sample_index, 2]) * (grid_h - block_h + 1))
            left = int(float(random_values[sample_index, 3]) * (grid_w - block_w + 1))
            bottom = top + block_h
            right = left + block_w
            target[sample_index, top:bottom, left:right] = 0.0
            degraded[
                sample_index,
                :,
                top * cell_h:bottom * cell_h,
                left * cell_w:right * cell_w,
            ] = source[
                sample_index,
                :,
                top * cell_h:bottom * cell_h,
                left * cell_w:right * cell_w,
            ]
        return degraded, target.flatten(1)

    def patch_reliability_auxiliary_loss(self, images, camera_ids=None):
        """Train only the gate from known synthetic visibility labels.

        The Transformer path is evaluated without gradients.  Consequently the
        auxiliary loss cannot distort the backbone or Cayley maps, while the
        gate receives no identity loss through the retrieval path.
        """
        if not self.patch_reliability_enabled:
            return None, {}
        degraded, target = self._patch_mix_degradation(images)
        with torch.no_grad():
            tokens = self._patch_embed_with_camera_transport(degraded, camera_ids)
            cls_tokens = self.cls_token.expand(images.shape[0], -1, -1)
            tokens = torch.cat([cls_tokens, tokens], dim=1)
            if self.cam_num > 0 and self.view_num > 0:
                raise RuntimeError(
                    'patch reliability smoke does not support joint camera/view SIE'
                )
            if self.cam_num > 0:
                tokens = tokens + self.pos_embed + self.sie_xishu * self.sie_embed[
                    camera_ids
                ]
            else:
                tokens = tokens + self.pos_embed
            tokens = self.pos_drop(tokens)

        losses = []
        visible_probabilities = []
        occluded_probabilities = []
        for block in self.blocks:
            with torch.no_grad():
                normalized = block.norm1(tokens)
            layer_loss, layer_stats = self.patch_reliability_gate.balanced_loss(
                normalized, target
            )
            losses.append(layer_loss)
            visible_probabilities.append(layer_stats['visible_probability'])
            occluded_probabilities.append(layer_stats['occluded_probability'])
            with torch.no_grad():
                tokens = block(tokens)
        loss = torch.stack(losses).mean()
        stats = {
            'loss': float(loss.detach()),
            'visible_probability': sum(visible_probabilities) / len(visible_probabilities),
            'occluded_probability': sum(occluded_probabilities) / len(occluded_probabilities),
            'target_visible_fraction': float(target.mean()),
        }
        return loss, stats

    def configure_view_token_adapter(
        self,
        enabled=False,
        layer=8,
        rank=32,
        max_relative_norm=0.10,
    ):
        """Attach a bounded Aerial-only residual adapter after one ViT block."""
        self.view_token_adapter_enabled = bool(enabled)
        self.view_token_adapter_layer = int(layer)
        self.view_token_adapter_max_relative_norm = float(max_relative_norm)
        self.last_view_token_adapter_stats = {}
        if not self.view_token_adapter_enabled:
            self.view_token_adapter_norm = None
            self.view_token_adapter_down = None
            self.view_token_adapter_up = None
            return
        if not 1 <= self.view_token_adapter_layer <= len(self.blocks):
            raise ValueError('VIEW_TOKEN_ADAPTER_LAYER must be a valid block index')
        if not 0 < int(rank) <= self.embed_dim:
            raise ValueError('VIEW_TOKEN_ADAPTER_RANK must be in [1, embed_dim]')
        if not 0.0 < self.view_token_adapter_max_relative_norm <= 1.0:
            raise ValueError('VIEW_TOKEN_ADAPTER_MAX_RELATIVE_NORM must be in (0, 1]')
        self.view_token_adapter_norm = nn.LayerNorm(self.embed_dim)
        self.view_token_adapter_down = nn.Linear(self.embed_dim, int(rank), bias=False)
        self.view_token_adapter_up = nn.Linear(int(rank), self.embed_dim, bias=False)
        nn.init.normal_(self.view_token_adapter_down.weight, std=0.02)
        nn.init.zeros_(self.view_token_adapter_up.weight)

    def configure_view_orthogonal_token(self, enabled=False, stop_gradient=True):
        """Add a learned view token and remove its direction from final CLS.

        The token participates in every Transformer block and therefore reads
        the same patch evidence as CLS.  At the output, the identity descriptor
        is projected onto the token's orthogonal complement.  Detaching the
        projection direction prevents identity losses from redefining the
        nuisance token; the token itself is supervised by the wrapper's binary
        Ground/Aerial classifier.
        """
        self.view_orthogonal_token_enabled = bool(enabled)
        self.view_orthogonal_token_stop_gradient = bool(stop_gradient)
        self.last_view_orthogonal_token_stats = {}
        if not self.view_orthogonal_token_enabled:
            self.view_orthogonal_token = None
            self.view_orthogonal_pos_embed = None
            return
        self.view_orthogonal_token = nn.Parameter(
            torch.empty(self.embed_dim)
        )
        self.view_orthogonal_pos_embed = nn.Parameter(
            torch.zeros(self.embed_dim)
        )
        trunc_normal_(self.view_orthogonal_token, std=.02)
        trunc_normal_(self.view_orthogonal_pos_embed, std=.02)

    def configure_cross_view_evidence_token(self, enabled=False):
        """Add one all-layer token dedicated to cross-view identity evidence."""
        self.cross_view_evidence_token_enabled = bool(enabled)
        self.last_cross_view_evidence_token_stats = {}
        if not self.cross_view_evidence_token_enabled:
            self.cross_view_evidence_token = None
            self.cross_view_evidence_pos_embed = None
            return
        self.cross_view_evidence_token = nn.Parameter(
            torch.empty(self.embed_dim)
        )
        self.cross_view_evidence_pos_embed = nn.Parameter(
            torch.zeros(self.embed_dim)
        )
        trunc_normal_(self.cross_view_evidence_token, std=.02)
        trunc_normal_(self.cross_view_evidence_pos_embed, std=.02)

    def configure_view_canonical_pooling(
        self,
        enabled=False,
        layer=8,
        num_queries=4,
        rank=32,
        max_relative_norm=0.05,
        view_dropout=0.20,
        final_cls=False,
        attention_temperature=0.0,
    ):
        """Attach one view-conditioned canonical patch reader after a block."""
        self.view_canonical_pooling_enabled = bool(enabled)
        self.view_canonical_pooling_layer = int(layer)
        self.view_canonical_pooling_final_cls = bool(final_cls)
        self.last_view_canonical_pooling_stats = {}
        if not self.view_canonical_pooling_enabled:
            self.view_canonical_pooling = None
            return
        if not 1 <= self.view_canonical_pooling_layer <= len(self.blocks):
            raise ValueError(
                'VIEW_CANONICAL_POOLING_LAYER must be a valid block index'
            )
        self.view_canonical_pooling = ViewCanonicalCLSPooling(
            feature_dim=self.embed_dim,
            num_queries=num_queries,
            rank=rank,
            max_relative_norm=max_relative_norm,
            view_dropout=view_dropout,
            attention_temperature=attention_temperature,
        )

    def configure_camera_token_transport(
        self,
        enabled=False,
        num_cameras=7,
        aerial_only=True,
        max_angle_degrees=12.0,
        max_log_scale=0.10,
        max_translation=0.10,
    ):
        """Attach a bounded camera-conditioned inverse warp to patch tokens.

        Each camera owns only four raw parameters: in-plane angle, isotropic
        log scale and x/y translation.  Their tanh-bounded values define the
        output-to-input sampling grid, as in a weak camera-coordinate change.
        This keeps the operation spatial (not a rotation in feature-channel
        space), preserves the CLS token, and initializes to exact identity.
        """
        self.camera_token_transport_enabled = bool(enabled)
        self.camera_token_transport_aerial_only = bool(aerial_only)
        self.last_camera_token_transport_stats = {}
        if not self.camera_token_transport_enabled:
            self.camera_token_transport_raw = None
            return
        if int(num_cameras) <= 0:
            raise ValueError('CAMERA_TOKEN_TRANSPORT_NUM_CAMERAS must be positive')
        if not 0.0 < float(max_angle_degrees) <= 45.0:
            raise ValueError('CAMERA_TOKEN_TRANSPORT_MAX_ANGLE_DEGREES must be in (0, 45]')
        if not 0.0 < float(max_log_scale) <= 0.5:
            raise ValueError('CAMERA_TOKEN_TRANSPORT_MAX_LOG_SCALE must be in (0, 0.5]')
        if not 0.0 < float(max_translation) <= 0.5:
            raise ValueError('CAMERA_TOKEN_TRANSPORT_MAX_TRANSLATION must be in (0, 0.5]')
        self.camera_token_transport_num_cameras = int(num_cameras)
        self.camera_token_transport_max_angle = float(max_angle_degrees) * torch.pi / 180.0
        self.camera_token_transport_max_log_scale = float(max_log_scale)
        self.camera_token_transport_max_translation = float(max_translation)
        self.camera_token_transport_raw = nn.Parameter(
            torch.zeros(self.camera_token_transport_num_cameras, 4)
        )

    def _apply_camera_token_transport(self, patch_tokens, camera_ids):
        if not self.camera_token_transport_enabled:
            return patch_tokens
        if camera_ids is None:
            raise ValueError('camera ids are required when camera token transport is enabled')
        camera_ids = camera_ids.to(patch_tokens.device).long()
        if camera_ids.ndim != 1 or camera_ids.numel() != patch_tokens.size(0):
            raise ValueError('camera ids must provide one id per patch-token sample')
        if camera_ids.min() < 0 or camera_ids.max() >= self.camera_token_transport_num_cameras:
            raise ValueError('camera id is outside CAMERA_TOKEN_TRANSPORT_NUM_CAMERAS')
        active = camera_ids.ge(5) if self.camera_token_transport_aerial_only else torch.ones_like(camera_ids, dtype=torch.bool)
        if not active.any():
            self.last_camera_token_transport_stats = {
                'active_samples': 0.0,
                'angle_degrees': 0.0,
                'scale': 1.0,
                'translation': 0.0,
            }
            return patch_tokens

        raw = self.camera_token_transport_raw[camera_ids[active]]
        angle = self.camera_token_transport_max_angle * torch.tanh(raw[:, 0])
        log_scale = self.camera_token_transport_max_log_scale * torch.tanh(raw[:, 1])
        translation = self.camera_token_transport_max_translation * torch.tanh(raw[:, 2:])
        scale = torch.exp(log_scale)
        cos_angle, sin_angle = torch.cos(angle), torch.sin(angle)
        theta = torch.zeros(raw.size(0), 2, 3, dtype=patch_tokens.dtype, device=patch_tokens.device)
        theta[:, 0, 0] = (scale * cos_angle).to(theta.dtype)
        theta[:, 0, 1] = (-scale * sin_angle).to(theta.dtype)
        theta[:, 1, 0] = (scale * sin_angle).to(theta.dtype)
        theta[:, 1, 1] = (scale * cos_angle).to(theta.dtype)
        theta[:, :, 2] = translation.to(theta.dtype)

        height, width = self.patch_embed.num_y, self.patch_embed.num_x
        active_tokens = patch_tokens[active]
        token_map = active_tokens.transpose(1, 2).reshape(
            active_tokens.size(0), self.embed_dim, height, width
        )
        grid = F.affine_grid(theta, token_map.shape, align_corners=True)
        warped = F.grid_sample(
            token_map, grid, mode='bilinear', padding_mode='border', align_corners=True
        ).flatten(2).transpose(1, 2)
        output = patch_tokens.clone()
        output[active] = warped
        self.last_camera_token_transport_stats = {
            'active_samples': float(active.sum().detach()),
            'angle_degrees': float((angle.abs().mean() * 180.0 / torch.pi).detach()),
            'scale': float(scale.mean().detach()),
            'translation': float(translation.norm(dim=-1).mean().detach()),
        }
        return output

    def _patch_embed_with_camera_transport(self, x, camera_ids=None):
        return self._apply_camera_token_transport(self.patch_embed(x), camera_ids)

    def _apply_view_token_adapter(self, tokens, view_ids):
        if not self.view_token_adapter_enabled:
            return tokens
        if view_ids is None:
            raise ValueError('view_ids are required when the view token adapter is enabled')
        aerial_mask = view_ids.to(tokens.device).eq(1)
        if not aerial_mask.any():
            self.last_view_token_adapter_stats = {
                'aerial_samples': 0.0,
                'relative_norm': 0.0,
                'max_relative_norm': 0.0,
            }
            return tokens
        aerial_tokens = tokens[aerial_mask]
        raw_delta = self.view_token_adapter_up(
            F.gelu(self.view_token_adapter_down(self.view_token_adapter_norm(aerial_tokens)))
        )
        token_norm = aerial_tokens.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_delta_norm = raw_delta.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        raw_relative_norm = raw_delta_norm / token_norm
        bounded_relative_norm = self.view_token_adapter_max_relative_norm * torch.tanh(
            raw_relative_norm / self.view_token_adapter_max_relative_norm
        )
        delta = raw_delta * (bounded_relative_norm / raw_delta_norm).to(raw_delta.dtype)
        output = tokens.clone()
        output[aerial_mask] = aerial_tokens + delta
        relative_norm = delta.float().norm(dim=-1) / token_norm.squeeze(-1)
        self.last_view_token_adapter_stats = {
            'aerial_samples': float(aerial_mask.sum().detach()),
            'relative_norm': float(relative_norm.mean().detach()),
            'max_relative_norm': float(relative_norm.max().detach()),
        }
        return output

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {
            'pos_embed',
            'cls_token',
            'view_orthogonal_token',
            'view_orthogonal_pos_embed',
            'cross_view_evidence_token',
            'cross_view_evidence_pos_embed',
        }

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.fc = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def get_shallow_feature_map(self, x):
        if hasattr(self.patch_embed, 'conv'):
            x = self.patch_embed.conv(x)
        else:
            B, C, H, W = x.shape
            assert H == self.patch_embed.img_size[0] and W == self.patch_embed.img_size[1], \
                f"Input image size ({H}*{W}) doesn't match model ({self.patch_embed.img_size[0]}*{self.patch_embed.img_size[1]})."
        return self.patch_embed.proj(x)

    def forward_with_feature_map(self, x, feature_layer=0, camera_ids=None):
        """Return the final CLS feature and a spatial token map from one forward pass.

        feature_layer=0 captures the patch embedding. Positive values capture the
        patch tokens after that Transformer block (1-based).
        """
        B = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        captured_tokens = x if feature_layer <= 0 else None

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block_index, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if block_index == feature_layer:
                captured_tokens = x[:, 1:]

        x = self.norm(x)
        if captured_tokens is None:
            captured_tokens = x[:, 1:]

        feature_map = captured_tokens.transpose(1, 2).reshape(
            B,
            self.embed_dim,
            self.patch_embed.num_y,
            self.patch_embed.num_x,
        ).contiguous()
        return x[:, 0], feature_map

    def forward_with_final_tokens(self, x, camera_ids=None):
        """Return final CLS and all normalized final-block patch tokens."""
        batch = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]

    def forward_with_view_orthogonal_token(self, x, camera_ids=None):
        """Return hard-projected identity CLS and the learned view token."""
        if not self.view_orthogonal_token_enabled:
            raise RuntimeError('view orthogonal token is not enabled')
        batch = x.shape[0]
        patch_tokens = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        view_tokens = self.view_orthogonal_token.view(1, 1, -1).expand(
            batch, -1, -1
        )
        x = torch.cat([cls_tokens, view_tokens, patch_tokens], dim=1)
        position = torch.cat(
            [
                self.pos_embed[:, :1],
                self.view_orthogonal_pos_embed.view(1, 1, -1),
                self.pos_embed[:, 1:],
            ],
            dim=1,
        )
        x = self.pos_drop(x + position)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        raw_identity = x[:, 0]
        view_feature = x[:, 1]
        with torch.cuda.amp.autocast(enabled=False):
            identity_float = raw_identity.float()
            view_unit = F.normalize(view_feature.float(), dim=1, eps=1e-6)
            projection_direction = (
                view_unit.detach()
                if self.view_orthogonal_token_stop_gradient
                else view_unit
            )
            coefficient = (
                identity_float * projection_direction
            ).sum(dim=1, keepdim=True)
            removed = coefficient * projection_direction
            purified_float = identity_float - removed
            post_inner = (purified_float * projection_direction).sum(dim=1)
            identity_norm = identity_float.norm(dim=1).clamp_min(1e-6)
            self.last_view_orthogonal_token_stats = {
                'raw_abs_cosine': float(
                    coefficient.detach().abs().div(
                        identity_norm.unsqueeze(1)
                    ).mean()
                ),
                'post_abs_inner': float(post_inner.detach().abs().mean()),
                'removed_relative_norm': float(
                    removed.detach().norm(dim=1).div(identity_norm).mean()
                ),
                'view_token_norm': float(
                    view_feature.detach().float().norm(dim=1).mean()
                ),
            }
        return purified_float.to(raw_identity.dtype), view_feature, raw_identity

    def forward_with_cross_view_evidence_token(self, x, camera_ids=None):
        """Return the ordinary identity CLS and one jointly formed evidence token."""
        if not self.cross_view_evidence_token_enabled:
            raise RuntimeError('cross-view evidence token is not enabled')
        batch = x.shape[0]
        patch_tokens = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        evidence_tokens = self.cross_view_evidence_token.view(
            1, 1, -1
        ).expand(batch, -1, -1)
        x = torch.cat([cls_tokens, evidence_tokens, patch_tokens], dim=1)
        position = torch.cat(
            [
                self.pos_embed[:, :1],
                self.cross_view_evidence_pos_embed.view(1, 1, -1),
                self.pos_embed[:, 1:],
            ],
            dim=1,
        )
        x = self.pos_drop(x + position)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        identity_feature = x[:, 0]
        evidence_feature = x[:, 1]
        with torch.no_grad():
            normalized_identity = F.normalize(
                identity_feature.float(), dim=1, eps=1e-6
            )
            normalized_evidence = F.normalize(
                evidence_feature.float(), dim=1, eps=1e-6
            )
            self.last_cross_view_evidence_token_stats = {
                'cls_evidence_abs_cosine': float(
                    (normalized_identity * normalized_evidence)
                    .sum(dim=1).abs().mean()
                ),
                'evidence_token_norm': float(
                    evidence_feature.float().norm(dim=1).mean()
                ),
            }
        return identity_feature, evidence_feature

    def forward_with_intermediate_cls(self, x, feature_layer, camera_ids=None):
        """Return final CLS plus the CLS token after a selected Transformer block."""
        return self.forward_with_intermediate_clses(x, (feature_layer,), camera_ids)

    def forward_with_intermediate_clses(self, x, feature_layers, camera_ids=None):
        """Return final CLS and requested intermediate CLS tokens in one pass."""
        feature_layers = tuple(int(layer) for layer in feature_layers)
        if not feature_layers:
            raise ValueError('feature_layers must not be empty')
        if len(set(feature_layers)) != len(feature_layers):
            raise ValueError('feature_layers must be unique')
        if any(layer < 1 or layer > len(self.blocks) for layer in feature_layers):
            raise ValueError(
                'feature_layers must be in [1, {}]'.format(len(self.blocks))
            )
        B = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        view_ids = None if camera_ids is None else camera_ids.ge(5).long()
        residual_transport = self._begin_progressive_view_residual_transport(
            view_ids
        )
        requested_layers = set(feature_layers)
        intermediate_clses = {}
        for block_index, blk in enumerate(self.blocks, start=1):
            before_block = x
            x = blk(x)
            if residual_transport is not None:
                x = residual_transport.route(
                    before_block, x, view_ids, block_index
                )
            x = self._apply_transition_residual_gate(
                block_index, before_block, x
            )
            if block_index in requested_layers:
                intermediate_clses[block_index] = x[:, 0]
        self._finish_progressive_view_residual_transport(residual_transport)
        x = self.norm(x)
        return x[:, 0], tuple(intermediate_clses[layer] for layer in feature_layers)

    def forward_with_view_adapter(self, x, view_ids=None, feature_layers=(), camera_ids=None):
        """Run ViT once, applying the bounded Aerial adapter after its target block."""
        feature_layers = tuple(int(layer) for layer in feature_layers)
        if len(set(feature_layers)) != len(feature_layers):
            raise ValueError('feature_layers must be unique')
        if any(layer < 1 or layer > len(self.blocks) for layer in feature_layers):
            raise ValueError(
                'feature_layers must be in [1, {}]'.format(len(self.blocks))
            )
        B = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        requested_layers = set(feature_layers)
        intermediate_clses = {}
        for block_index, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if (
                self.view_token_adapter_enabled
                and block_index == self.view_token_adapter_layer
            ):
                x = self._apply_view_token_adapter(x, view_ids)
            if block_index in requested_layers:
                intermediate_clses[block_index] = x[:, 0]
        x = self.norm(x)
        return x[:, 0], tuple(intermediate_clses[layer] for layer in feature_layers)

    def forward_with_view_canonical_pooling(
        self, x, view_ids=None, camera_ids=None
    ):
        """Correct an intermediate or final CLS from detached patch tokens."""
        if not self.view_canonical_pooling_enabled:
            raise RuntimeError('view canonical pooling is not enabled')
        if view_ids is None:
            raise ValueError('view_ids are required by view canonical pooling')
        batch_size = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        if self.cam_num > 0 and self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[
                camera_ids * self.view_num + view_ids
            ]
        elif self.cam_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[camera_ids]
        elif self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[view_ids]
        else:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        loss_feature = None
        for block_index, block in enumerate(self.blocks, start=1):
            x = block(x)
            if (
                not self.view_canonical_pooling_final_cls
                and block_index == self.view_canonical_pooling_layer
            ):
                x, loss_feature, stats = self.view_canonical_pooling(
                    x, view_ids
                )
                self.last_view_canonical_pooling_stats = stats
        x = self.norm(x)
        if self.view_canonical_pooling_final_cls:
            x, loss_feature, stats = self.view_canonical_pooling(x, view_ids)
            self.last_view_canonical_pooling_stats = stats
        if loss_feature is None:
            raise RuntimeError('view canonical pooling insertion point was not reached')
        return x[:, 0], loss_feature

    def forward_with_progressive_view_sidecar(self, x, view_ids, camera_ids=None):
        """Read every block with a recurrent sidecar and fuse only at the end."""
        if not self.progressive_view_sidecar_enabled:
            raise RuntimeError('progressive view sidecar is not enabled')
        if view_ids is None:
            raise ValueError('view_ids are required by the progressive view sidecar')
        batch_size = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        if self.cam_num > 0 and self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[
                camera_ids * self.view_num + view_ids
            ]
        elif self.cam_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[camera_ids]
        elif self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[view_ids]
        else:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        side_tokens = self.progressive_view_sidecar.initial_tokens(
            batch_size, x.device, x.dtype
        )
        for layer_index, block in enumerate(self.blocks):
            x = block(x)
            side_tokens = self.progressive_view_sidecar.update(
                side_tokens, x[:, 1:], view_ids, layer_index
            )

        x = self.norm(x)
        fused, summary, stats = self.progressive_view_sidecar.fuse(x[:, 0], side_tokens)
        self.last_progressive_view_sidecar_stats = stats
        return fused, summary

    def forward_with_view_cls_query_routing(self, x, view_ids, camera_ids=None):
        """Run all blocks with the shared full-rank CLS-query router."""
        if not self.view_cls_query_routing_enabled:
            raise RuntimeError('view CLS-query routing is not enabled')
        if view_ids is None:
            raise ValueError('view_ids are required by view CLS-query routing')
        batch_size = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_ids)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        if self.cam_num > 0 and self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[
                camera_ids * self.view_num + view_ids
            ]
        elif self.cam_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[camera_ids]
        elif self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[view_ids]
        else:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        self.view_cls_query_router.begin_forward()
        for layer_index, block in enumerate(self.blocks):
            x = block(
                x,
                cls_query_router=self.view_cls_query_router,
                view_ids=view_ids,
                layer_index=layer_index,
            )
        self.last_view_cls_query_routing_stats = (
            self.view_cls_query_router.end_forward()
        )
        x = self.norm(x)
        return x[:, 0]

    def forward_features(self, x, camera_id, modal_id, view_id):
        B = x.shape[0]
        x = self._patch_embed_with_camera_transport(x, camera_id)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks

        x = torch.cat([cls_tokens, x], dim=1)

        if self.cam_num > 0 and self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[camera_id * self.view_num + view_id]
        elif self.cam_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[camera_id]
        elif self.view_num > 0:
            x = x + self.pos_embed + self.sie_xishu * self.sie_embed[view_id]
        else:
            x = x + self.pos_embed

        x = self.pos_drop(x)

        reliability_gate = (
            self.patch_reliability_gate
            if self.patch_reliability_enabled
            else None
        )
        if reliability_gate is not None:
            reliability_gate.begin_forward()
        innovation_gate = (
            self.cls_innovation_attention_gate
            if self.cls_innovation_attention_enabled
            else None
        )
        if innovation_gate is not None:
            innovation_gate.begin_forward()
        patch_view_router = (
            self.patch_view_router if self.patch_view_router_enabled else None
        )
        if patch_view_router is not None:
            if view_id is None:
                raise ValueError('patch-view routing requires Ground/Aerial ids')
            patch_view_router.begin_forward()
        coordinate_attention = (
            self.progressive_view_coordinate_attention
            if self.progressive_view_coordinate_attention_enabled
            else None
        )
        if coordinate_attention is not None:
            if camera_id is None or view_id is None:
                raise ValueError('PVCA requires camera and Ground/Aerial ids')
            coordinate_attention.begin_forward()
        residual_transport = self._begin_progressive_view_residual_transport(
            view_id
        )
        for block_index, blk in enumerate(self.blocks, start=1):
            if patch_view_router is not None:
                x = patch_view_router.route(
                    x,
                    view_id,
                    block_index - 1,
                    scale=self.patch_view_router_scale,
                )
            before_block = x
            x = blk(
                x,
                layer_index=block_index - 1,
                patch_reliability_gate=reliability_gate,
                patch_reliability_scale=self.patch_reliability_scale,
                cls_innovation_gate=innovation_gate,
                cls_innovation_scale=self.cls_innovation_attention_scale,
                coordinate_attention=coordinate_attention,
                camera_ids=camera_id,
                view_ids=view_id,
                coordinate_attention_scale=(
                    self.progressive_view_coordinate_attention_scale
                ),
            )
            if residual_transport is not None:
                x = residual_transport.route(
                    before_block, x, view_id, block_index
                )
            x = self._apply_transition_residual_gate(
                block_index, before_block, x
            )
            if (
                self.view_token_adapter_enabled
                and block_index == self.view_token_adapter_layer
            ):
                x = self._apply_view_token_adapter(x, view_id)

        if reliability_gate is not None:
            self.last_patch_reliability_stats = reliability_gate.end_forward()
            self.last_patch_reliability_stats['attention_scale'] = float(
                self.patch_reliability_scale
            )
        if innovation_gate is not None:
            (
                self.last_cls_innovation_prediction_loss,
                self.last_cls_innovation_attention_stats,
            ) = innovation_gate.end_forward(
                scale=self.cls_innovation_attention_scale
            )
        if patch_view_router is not None:
            (
                self.last_patch_view_router_loss,
                self.last_patch_view_router_stats,
            ) = patch_view_router.end_forward(self.patch_view_router_scale)
        if coordinate_attention is not None:
            (
                self.last_progressive_view_coordinate_loss,
                self.last_progressive_view_coordinate_stats,
            ) = coordinate_attention.end_forward()
        self._finish_progressive_view_residual_transport(residual_transport)
        x = self.norm(x)

        return x[:, 0]

    def forward(self, x, cam_label=None, modal_label=None, view_label=None):
        x = self.forward_features(x, cam_label, modal_label, view_label)
        return x

    def load_param(self, model_path):
        param_dict = torch.load(model_path, map_location='cpu', weights_only=False)
        count=0
        if 'model' in param_dict:
            param_dict = param_dict['model']
        if 'state_dict' in param_dict:
            param_dict = param_dict['state_dict']
        if 'teacher' in param_dict: ### for dino
            obj = param_dict["teacher"]
            print('Convert dino model......')
            newmodel = {}
            for k, v in obj.items():
                if k.startswith("module."):
                    k = k.replace("module.", "")
                if not k.startswith("backbone."):
                    continue
                old_k = k
                k = k.replace("backbone.", "")
                newmodel[k] = v
                param_dict = newmodel
        for k, v in param_dict.items():
            if 'head' in k or 'dist' in k or 'pre_logits' in k:
                continue
            if 'patch_embed.proj.weight' in k and len(v.shape) < 4:
                # For old models that I trained prior to conv based patchification
                O, I, H, W = self.patch_embed.proj.weight.shape
                v = v.reshape(O, -1, H, W)
            elif k == 'pos_embed' and v.shape != self.pos_embed.shape:
                # To resize pos embedding when using model at different size from pretrained weights
                if 'distilled' in model_path:
                    print('distill need to choose right cls token in the pth')
                    v = torch.cat([v[:, 0:1], v[:, 2:]], dim=1)
                v = resize_pos_embed(v, self.pos_embed, self.patch_embed.num_y, self.patch_embed.num_x, self.hw_ratio)
            try:
                self.state_dict()[k].copy_(v)
                count +=1
            except:
                print('===========================ERROR=========================')
                print('shape do not match in k :{}: param_dict{} vs self.state_dict(){}'.format(k, v.shape, self.state_dict()[k].shape))
        print('Load %d / %d layers.'%(count,len(self.state_dict().keys())))


def resize_pos_embed(posemb, posemb_new, hight, width, hw_ratio=1):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    ntok_new = posemb_new.shape[1]

    posemb_token, posemb_grid = posemb[:, :1], posemb[0, 1:]
    ntok_new -= 1

    gs_old_h = int(math.sqrt(len(posemb_grid)*hw_ratio))
    gs_old_w = gs_old_h // hw_ratio
    print('Resized position embedding from size:{} to size: {} with height:{} width: {}'.format(posemb.shape, posemb_new.shape, hight, width))
    posemb_grid = posemb_grid.reshape(1, gs_old_h, gs_old_w, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    posemb = torch.cat([posemb_token, posemb_grid], dim=1)
    return posemb


def vit_base_in(img_size=(256, 128), stride_size=16, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1, camera=0, view=0, local_feature=False, sie_xishu=1.5, **kwargs):
    model = TransReID(
        img_size=img_size, patch_size=16, stride_size=stride_size, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,\
        camera=camera, view=view, drop_path_rate=drop_path_rate, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, ics_embedding=False, \
        norm_layer=partial(nn.LayerNorm, eps=1e-6), sie_xishu=sie_xishu, local_feature=local_feature, hw_ratio=1, **kwargs)

    return model

def vit_ics_lup(img_size=(256, 128), stride_size=16, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.1, camera=0, view=0, local_feature=False, sie_xishu=1.5, **kwargs):
    model = TransReID(
        img_size=img_size, patch_size=16, stride_size=stride_size, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,\
        camera=camera, view=view, drop_path_rate=drop_path_rate, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, ics_embedding=True, \
        norm_layer=partial(nn.LayerNorm, eps=1e-6), sie_xishu=sie_xishu, local_feature=local_feature, hw_ratio=2, **kwargs)

    return model


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    # Cut & paste from PyTorch official master until it's in a few official releases - RW
    # Method based on https://people.sc.fsu.edu/~jburkardt/presentations/truncated_normal.pdf
    def norm_cdf(x):
        # Computes standard normal cumulative distribution function
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        print("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",)

    with torch.no_grad():
        # Values are generated by using a truncated uniform distribution and
        # then using the inverse CDF for the normal distribution.
        # Get upper and lower cdf values
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        # Uniformly fill tensor with values from [l, u], then translate to
        # [2l-1, 2u-1].
        tensor.uniform_(2 * l - 1, 2 * u - 1)

        # Use inverse cdf transform for normal distribution to get truncated
        # standard normal
        tensor.erfinv_()

        # Transform to proper mean, std
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)

        # Clamp to ensure it's in the proper range
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    r"""Fills the input Tensor with values drawn from a truncated
    normal distribution. The values are effectively drawn from the
    normal distribution :math:`\mathcal{N}(\text{mean}, \text{std}^2)`
    with values outside :math:`[a, b]` redrawn until they are within
    the bounds. The method used for generating the random values works
    best when :math:`a \leq \text{mean} \leq b`.
    Args:
        tensor: an n-dimensional `torch.Tensor`
        mean: the mean of the normal distribution
        std: the standard deviation of the normal distribution
        a: the minimum cutoff value
        b: the maximum cutoff value
    Examples:
        >>> w = torch.empty(3, 5)
        >>> nn.init.trunc_normal_(w)
    """
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)
