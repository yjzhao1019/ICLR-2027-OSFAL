import csv
import copy
import json
import logging
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
import torch.nn.functional as F
from loss.dynamic_view_neighborhood import DynamicViewNeighborhoodReconstruction
from loss.cross_view_prototype_loss import CrossViewPrototypeLoss
from datasets.identity_evidence import IdentityEvidenceSampler


def _dist_info():
    dist_on = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if dist_on else 0
    world_size = dist.get_world_size() if dist_on else 1
    return dist_on, rank, world_size


class BackboneViewConsensusAnnealer:
    """Stop-gradient controller for low-frequency exact Block-BVL consensus.

    The live DDP block is never differentiated by the controller. A private
    shadow copy receives the stopped input of the supervised block, so its
    full parameter-gradient direction can be compared across disjoint rank
    identity folds without touching the optimizer or DDP reducer state.
    """

    def __init__(self, cfg, model_meta, output_dir):
        self.enabled = bool(cfg.MODEL.BACKBONE_VIEW_CONSENSUS_ANNEAL_ENABLED)
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        self.interval = int(cfg.MODEL.BACKBONE_VIEW_CONSENSUS_UPDATE_INTERVAL)
        self.momentum = float(cfg.MODEL.BACKBONE_VIEW_CONSENSUS_EMA_MOMENTUM)
        self.min_scale = float(cfg.MODEL.BACKBONE_VIEW_CONSENSUS_MIN_SCALE)
        self.start_epoch = int(cfg.MODEL.BACKBONE_VIEW_CONSENSUS_START_EPOCH)
        self.ema = 0.0
        self.reference = 0.0
        self.scale = 1.0
        self.updates = 0
        self.last_raw = 0.0
        self.last_grad_norm = 0.0
        self.last_identity_overlap = 0
        self.last_kept_identities = 0
        self._capture_next = False
        self._captured_input = None
        self._hook = None
        self.shadow_block = None
        self.loss_fn = None
        self.trace_path = os.path.join(output_dir, 'bvl_consensus_trace.csv')

        if not self.enabled:
            return
        if self.world_size < 2:
            raise ValueError('BVL consensus annealing requires distributed training')
        if self.interval < 1:
            raise ValueError('BVL consensus update interval must be positive')
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError('BVL consensus EMA momentum must be in [0, 1)')
        if not 0.0 <= self.min_scale <= 1.0:
            raise ValueError('BVL consensus minimum scale must be in [0, 1]')
        if self.start_epoch < 1:
            raise ValueError('BVL consensus start epoch must be positive')
        if not getattr(model_meta, 'use_backbone_view_loss', False):
            raise ValueError('BVL consensus annealing requires backbone view loss')
        if len(model_meta.backbone_view_loss_layers) != 1:
            raise ValueError('BVL consensus annealing requires one fixed BVL layer')
        if any((
            getattr(model_meta, 'use_adaptive_view_layer_selection', False),
            getattr(model_meta, 'use_soft_view_layer_weighting', False),
            getattr(model_meta, 'use_transition_view_boundary_selection', False),
            getattr(model_meta, 'use_view_canonical_pooling', False),
            getattr(model_meta, 'use_view_token_adapter', False),
        )):
            raise ValueError('BVL consensus annealing is a fixed-layer control')

        self.layer = int(model_meta.backbone_view_loss_layers[0])
        self.source_block = model_meta.base.blocks[self.layer - 1]
        self.shadow_block = copy.deepcopy(self.source_block)
        self.shadow_block.train()
        self.loss_fn = CrossViewPrototypeLoss(
            temperature=cfg.MODEL.BACKBONE_VIEW_LOSS_TEMPERATURE,
        )
        self._hook = self.source_block.register_forward_pre_hook(self._capture_input)

    def _capture_input(self, _module, inputs):
        if self._capture_next:
            self._captured_input = inputs[0].detach()

    def arm(self, epoch, iteration):
        self._capture_next = bool(
            self.enabled
            and epoch >= self.start_epoch
            and iteration % self.interval == 0
        )
        self._captured_input = None
        return self._capture_next

    @staticmethod
    def _flatten_gradients(gradients, parameters):
        return torch.cat([
            (
                torch.zeros_like(parameter)
                if gradient is None else gradient
            ).detach().float().reshape(-1)
            for gradient, parameter in zip(gradients, parameters)
        ])

    def _disjoint_identity_mask(self, labels, epoch, iteration):
        local_ids = torch.unique(labels.detach()).sort().values
        gathered = [None for _ in range(self.world_size)]
        dist.all_gather_object(gathered, local_ids.cpu().tolist())
        overlap = 0
        for left in range(self.world_size):
            left_ids = set(gathered[left])
            for right in range(left + 1, self.world_size):
                overlap += len(left_ids.intersection(gathered[right]))
        self.last_identity_overlap = int(overlap)
        keep_ids = []
        for identity in local_ids.cpu().tolist():
            holders = [
                rank for rank, rank_ids in enumerate(gathered)
                if identity in rank_ids
            ]
            owner_position = (int(identity) + epoch + iteration) % len(holders)
            if holders[owner_position] == self.rank:
                keep_ids.append(identity)
        self.last_kept_identities = len(keep_ids)
        if self.last_kept_identities < 2:
            raise RuntimeError(
                'BVL consensus has fewer than two owned identities on rank {}'.format(
                    self.rank
                )
            )
        keep_ids = torch.tensor(keep_ids, device=labels.device, dtype=labels.dtype)
        mask = torch.isin(labels, keep_ids)
        kept_ids_by_rank = [None for _ in range(self.world_size)]
        dist.all_gather_object(kept_ids_by_rank, keep_ids.cpu().tolist())
        for left in range(self.world_size):
            left_ids = set(kept_ids_by_rank[left])
            for right in range(left + 1, self.world_size):
                if left_ids.intersection(kept_ids_by_rank[right]):
                    raise RuntimeError('BVL consensus ownership is not disjoint')
        return mask

    def update(self, epoch, iteration, labels, spectral_ids, view_ids, logger):
        if not self._capture_next:
            return self.scale
        self._capture_next = False
        if self._captured_input is None:
            raise RuntimeError('BVL consensus did not capture the supervised block input')
        identity_mask = self._disjoint_identity_mask(
            labels, epoch, iteration
        )

        self.shadow_block.load_state_dict(self.source_block.state_dict())
        self.shadow_block.train()
        parameters = tuple(self.shadow_block.parameters())
        with amp.autocast(enabled=True):
            shadow_output = self.shadow_block(self._captured_input)
            view_loss = self.loss_fn(
                shadow_output[identity_mask, 0],
                labels[identity_mask],
                spectral_ids[identity_mask],
                view_ids[identity_mask],
            )
        gradients = torch.autograd.grad(
            view_loss, parameters, allow_unused=True
        )
        vector = self._flatten_gradients(gradients, parameters)
        grad_norm = vector.norm().clamp_min(1e-16)
        normalized_sum = vector / grad_norm
        dist.all_reduce(normalized_sum, op=dist.ReduceOp.SUM)
        raw = (
            normalized_sum.double().square().sum() - self.world_size
        ) / (self.world_size * (self.world_size - 1))
        raw = float(raw.clamp(min=-1.0, max=1.0))
        nonnegative_raw = max(0.0, raw)
        if self.updates == 0:
            self.ema = nonnegative_raw
            self.reference = max(nonnegative_raw, 1e-12)
        else:
            self.ema = (
                self.momentum * self.ema
                + (1.0 - self.momentum) * nonnegative_raw
            )
            self.reference = max(self.reference, self.ema)
        self.scale = max(
            self.min_scale,
            min(1.0, self.ema / max(self.reference, 1e-12)),
        )
        self.updates += 1
        self.last_raw = raw
        self.last_grad_norm = float(grad_norm)
        self._captured_input = None

        if self.rank == 0:
            os.makedirs(os.path.dirname(self.trace_path), exist_ok=True)
            write_header = not os.path.isfile(self.trace_path)
            with open(self.trace_path, 'a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    'epoch', 'iteration', 'update', 'raw_consensus',
                    'ema_consensus', 'reference_consensus', 'weight_scale',
                    'view_loss', 'grad_norm', 'prototype_pairs',
                    'active_modalities', 'identity_overlap',
                    'kept_identities',
                ])
                if write_header:
                    writer.writeheader()
                writer.writerow({
                    'epoch': epoch,
                    'iteration': iteration + 1,
                    'update': self.updates,
                    'raw_consensus': '{:.8f}'.format(self.last_raw),
                    'ema_consensus': '{:.8f}'.format(self.ema),
                    'reference_consensus': '{:.8f}'.format(self.reference),
                    'weight_scale': '{:.8f}'.format(self.scale),
                    'view_loss': '{:.8f}'.format(float(view_loss.detach())),
                    'grad_norm': '{:.8f}'.format(self.last_grad_norm),
                    'prototype_pairs': self.loss_fn.last_stats['prototype_pairs'],
                    'active_modalities': self.loss_fn.last_stats['active_modalities'],
                    'identity_overlap': self.last_identity_overlap,
                    'kept_identities': self.last_kept_identities,
                })
            logger.info(
                'BVL consensus epoch %d iteration %d: raw=%+.6f ema=%.6f '
                'reference=%.6f scale=%.6f grad_norm=%.6f pairs=%d modalities=%d',
                epoch,
                iteration + 1,
                self.last_raw,
                self.ema,
                self.reference,
                self.scale,
                self.last_grad_norm,
                int(self.loss_fn.last_stats['prototype_pairs']),
                int(self.loss_fn.last_stats['active_modalities']),
            )
        del gradients, vector, shadow_output, view_loss
        return self.scale

    def state_dict(self):
        return {
            'ema': self.ema,
            'reference': self.reference,
            'scale': self.scale,
            'updates': self.updates,
            'last_raw': self.last_raw,
            'last_grad_norm': self.last_grad_norm,
            'last_identity_overlap': self.last_identity_overlap,
            'last_kept_identities': self.last_kept_identities,
        }

    def load_state_dict(self, state):
        if not state:
            return
        for key in self.state_dict():
            if key in state:
                setattr(self, key, state[key])


def _freeze_batchnorm_statistics(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'])


def _atomic_torch_save(payload, path):
    tmp_path = '{}.tmp.{}'.format(path, os.getpid())
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_save(payload, path):
    tmp_path = '{}.tmp.{}'.format(path, os.getpid())
    with open(tmp_path, 'w') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
    os.replace(tmp_path, path)


def _should_run_validation(cfg, epoch):
    dense_after = int(cfg.SOLVER.EVAL_DENSE_AFTER_EPOCH)
    if dense_after >= 0 and epoch > dense_after:
        return True
    return epoch % int(cfg.SOLVER.EVAL_PERIOD) == 0


def _cls_innovation_schedule(cfg, epoch):
    """Return attention/cross-view scale and total CIA objective scale."""
    warmup_epochs = int(cfg.MODEL.CLS_INNOVATION_WARMUP_EPOCHS)
    rampup_epochs = int(cfg.MODEL.CLS_INNOVATION_RAMPUP_EPOCHS)
    decay_start = int(cfg.MODEL.CLS_INNOVATION_DECAY_START_EPOCH)
    decay_end = int(cfg.MODEL.CLS_INNOVATION_DECAY_END_EPOCH)

    if epoch <= warmup_epochs:
        attention_scale = 0.0
    elif rampup_epochs > 0:
        attention_scale = min(
            1.0, float(epoch - warmup_epochs) / rampup_epochs
        )
    else:
        attention_scale = 1.0

    objective_scale = 1.0
    if decay_start > 0 or decay_end > 0:
        if decay_start <= 0 or decay_end <= decay_start:
            raise ValueError(
                'CLS innovation decay requires 0 < start < end'
            )
        if epoch > decay_start:
            attention_scale *= max(
                0.0,
                float(decay_end - epoch) / float(decay_end - decay_start),
            )
        if epoch >= decay_end:
            attention_scale = 0.0
            # Multiply by zero instead of dropping the loss so every DDP rank
            # retains a zero-gradient graph for the CIA-only parameters.
            objective_scale = 0.0
    return attention_scale, objective_scale


def _save_best_model_weights(cfg, epoch, model, mAP, cmc, logger):
    if not cfg.SOLVER.SAVE_BEST_WEIGHTS:
        return

    state_path = os.path.join(cfg.OUTPUT_DIR, 'best_metrics.json')
    if os.path.isfile(state_path):
        with open(state_path, 'r') as stream:
            best_state = json.load(stream)
    else:
        best_state = {}

    model_meta = model.module if hasattr(model, 'module') else model
    model_state = None
    updated = False
    candidates = (
        ('mAP', float(mAP), float(cmc[0])),
        ('rank1', float(cmc[0]), float(mAP)),
    )
    for metric_name, score, tie_break in candidates:
        record = best_state.get(metric_name)
        weight_path = os.path.join(
            cfg.OUTPUT_DIR,
            '{}_best_{}.pth'.format(cfg.MODEL.NAME, metric_name),
        )
        is_better = (
            record is None
            or score > float(record['score'])
            or (
                score == float(record['score'])
                and tie_break > float(record['tie_break'])
            )
            or not os.path.isfile(weight_path)
        )
        if not is_better:
            continue

        if model_state is None:
            model_state = model_meta.state_dict()
        _atomic_torch_save(model_state, weight_path)
        best_state[metric_name] = {
            'epoch': int(epoch),
            'score': score,
            'tie_break': tie_break,
            'mAP': float(mAP),
            'rank1': float(cmc[0]),
            'rank5': float(cmc[4]),
            'rank10': float(cmc[9]),
            'weight': os.path.basename(weight_path),
        }
        logger.info(
            'Saved new best-%s model at epoch %d: mAP %.2f%%, Rank-1 %.2f%%',
            metric_name,
            epoch,
            mAP * 100,
            cmc[0] * 100,
        )
        updated = True

    if updated:
        _atomic_json_save(best_state, state_path)


def _save_training_checkpoint(
        cfg,
        epoch,
        model,
        center_criterion,
        optimizer,
        optimizer_center,
        scheduler,
        scaler,
        proto_bank,
        dvnr=None,
        backbone_view_consensus=None):
    dist_on, rank, world_size = _dist_info()
    local_rng = _capture_rng_state()
    if dist_on:
        rng_states = [None] * world_size
        dist.all_gather_object(rng_states, local_rng)
    else:
        rng_states = [local_rng]

    if rank != 0:
        return

    model_meta = model.module if hasattr(model, 'module') else model
    payload = {
        'format_version': 1,
        'epoch': epoch,
        'model': model_meta.state_dict(),
        'center_criterion': center_criterion.state_dict(),
        'optimizer': optimizer.state_dict(),
        'optimizer_center': optimizer_center.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'prototype_bank': proto_bank.state_dict() if proto_bank is not None else None,
        'dvnr': dvnr.state_dict() if dvnr is not None else None,
        'backbone_view_consensus': (
            backbone_view_consensus.state_dict()
            if backbone_view_consensus is not None
            and backbone_view_consensus.enabled
            else None
        ),
        'rng_states': rng_states,
        'config': str(cfg),
    }
    _atomic_torch_save(payload, os.path.join(cfg.OUTPUT_DIR, 'checkpoint_last.pth'))


def _load_training_checkpoint(
        path,
        model,
        center_criterion,
        optimizer,
        optimizer_center,
        scheduler,
        scaler,
        proto_bank,
        logger,
        dvnr=None,
        backbone_view_consensus=None):
    checkpoint = torch.load(path, map_location='cpu')
    model_meta = model.module if hasattr(model, 'module') else model
    model_meta.load_state_dict(checkpoint['model'])
    center_criterion.load_state_dict(checkpoint['center_criterion'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    optimizer_center.load_state_dict(checkpoint['optimizer_center'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    scaler.load_state_dict(checkpoint['scaler'])
    if proto_bank is not None and checkpoint.get('prototype_bank') is not None:
        proto_bank.load_state_dict(checkpoint['prototype_bank'])
    if dvnr is not None and checkpoint.get('dvnr') is not None:
        dvnr.load_state_dict(checkpoint['dvnr'])
    if (
        backbone_view_consensus is not None
        and checkpoint.get('backbone_view_consensus') is not None
    ):
        backbone_view_consensus.load_state_dict(
            checkpoint['backbone_view_consensus']
        )

    _, rank, _ = _dist_info()
    rng_states = checkpoint.get('rng_states') or []
    if rng_states:
        _restore_rng_state(rng_states[min(rank, len(rng_states) - 1)])
    if rank == 0:
        logger.info(
            'Resumed full training state from %s at epoch %d',
            path,
            checkpoint['epoch'],
        )
    return int(checkpoint['epoch'])


def _evaluation_state_path(output_dir):
    return os.path.join(output_dir, 'evaluation_completed_epoch.txt')


def _read_completed_evaluation(output_dir):
    path = _evaluation_state_path(output_dir)
    if not os.path.isfile(path):
        return 0
    with open(path, 'r') as stream:
        value = stream.read().strip()
    return int(value) if value else 0


def _mark_evaluation_complete(output_dir, epoch):
    path = _evaluation_state_path(output_dir)
    tmp_path = '{}.tmp.{}'.format(path, os.getpid())
    with open(tmp_path, 'w') as stream:
        stream.write('{}\n'.format(epoch))
    os.replace(tmp_path, path)


def _record_metrics(output_dir, epoch, mAP, cmc):
    path = os.path.join(output_dir, 'metrics_per_epoch.csv')
    rows = {}
    if os.path.isfile(path):
        with open(path, 'r', newline='') as stream:
            for row in csv.DictReader(stream):
                rows[int(row['epoch'])] = row
    rows[epoch] = {
        'epoch': epoch,
        'mAP': '{:.8f}'.format(float(mAP)),
        'rank1': '{:.8f}'.format(float(cmc[0])),
        'rank5': '{:.8f}'.format(float(cmc[4])),
        'rank10': '{:.8f}'.format(float(cmc[9])),
    }
    tmp_path = '{}.tmp.{}'.format(path, os.getpid())
    with open(tmp_path, 'w', newline='') as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=['epoch', 'mAP', 'rank1', 'rank5', 'rank10'],
        )
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp_path, path)


def _run_validation(cfg, model, evaluator, val_loaders, num_querys, logger, epoch):
    evaluator.reset()
    eval_model = model.module if hasattr(model, 'module') else model
    eval_model.eval()
    dist_on, rank, world_size = _dist_info()

    for mode, (val_loader, num_query) in enumerate(
            zip(val_loaders, num_querys), start=1):
        evaluator.set_query_num(mode, num_query)
        if dist_on and (mode - 1) % world_size != rank:
            continue

        for img, vid, camid, camidt, modid, _ in val_loader:
            with torch.no_grad():
                img = img.to('cuda')
                feat = eval_model(
                    img,
                    camids=camidt.to('cuda'),
                    mode=mode,
                )
                evaluator.update((feat, vid, camid, modid), mode)

    evaluator.split_all()
    cmc, mAP, spectral_results, *_ = evaluator.compute()
    if cmc is not None:
        if cfg.TEST.EVAL_VIEW_PAIRS:
            protocols = {
                'epoch': epoch, 'units': 'fractions',
                'merged': dict(mAP=float(mAP), rank1=float(cmc[0]), rank5=float(cmc[4]), rank10=float(cmc[9])),
                'views': evaluator.last_view_results,
                'spectral': {
                    '{}_to_{}'.format(int(q), int(g)): dict(mAP=float(ap), rank1=float(c[0]), rank5=float(c[4]), rank10=float(c[9]))
                    for q, g, c, ap in spectral_results
                },
            }
            with open(os.path.join(cfg.OUTPUT_DIR, 'protocols_epoch{}.json'.format(epoch)), 'w') as handle:
                json.dump(protocols, handle, indent=2)
        logger.info('Validation Results - Epoch: %d', epoch)
        logger.info('mAP: %.2f%%', mAP * 100)
        for r in (1, 5, 10):
            logger.info('CMC curve, Rank-%-2d: %.2f%%', r, cmc[r - 1] * 100)
        _record_metrics(cfg.OUTPUT_DIR, epoch, mAP, cmc)
        _save_best_model_weights(cfg, epoch, model, mAP, cmc, logger)
        _mark_evaluation_complete(cfg.OUTPUT_DIR, epoch)
    torch.cuda.empty_cache()
    if dist_on:
        dist.barrier()
    return cmc, mAP


def _meter_value(value):
    if value is None:
        return 0.0
    if torch.is_tensor(value):
        return value.detach().float().item()
    return float(value)


def _get_fcrl_stats(model):
    model_meta = model.module if hasattr(model, 'module') else model
    fcrl_module = getattr(model_meta, 'fcrl_loss', None)
    return getattr(fcrl_module, 'last_stats', {}) if fcrl_module is not None else {}


def _get_backbone_view_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_backbone_view_loss', None),
        getattr(model_meta, 'last_backbone_view_stats', {}),
    )


def _get_cross_view_relational_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_cross_view_relational_loss', None),
        getattr(model_meta, 'last_cross_view_relational_stats', {}),
    )


def _get_progressive_view_sidecar_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_progressive_view_sidecar_loss', None),
        getattr(model_meta, 'last_progressive_view_sidecar_stats', {}),
    )


def _get_view_cls_query_routing_stats(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return getattr(model_meta, 'last_view_cls_query_routing_stats', {})


def _get_patch_reliability_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_patch_reliability_loss', None),
        getattr(model_meta, 'last_patch_reliability_stats', {}),
    )


def _get_channel_reliability_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_channel_reliability_loss', None),
        getattr(model_meta, 'last_channel_reliability_stats', {}),
    )


def _get_view_orthogonal_token_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_view_orthogonal_token_loss', None),
        getattr(model_meta, 'last_view_orthogonal_token_stats', {}),
    )


def _get_cross_view_evidence_token_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_cross_view_evidence_token_loss', None),
        getattr(model_meta, 'last_cross_view_evidence_token_stats', {}),
    )


def _get_cls_innovation_attention_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_cls_innovation_attention_loss', None),
        getattr(model_meta, 'last_cls_innovation_attention_stats', {}),
    )


def _get_patch_view_router_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    base = getattr(model_meta, 'base', None)
    return (
        getattr(base, 'last_patch_view_router_loss', None),
        getattr(base, 'last_patch_view_router_stats', {}),
    )


def _get_progressive_view_coordinate_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    base = getattr(model_meta, 'base', None)
    return (
        getattr(base, 'last_progressive_view_coordinate_loss', None),
        getattr(base, 'last_progressive_view_coordinate_stats', {}),
    )


def _get_progressive_view_residual_transport_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(
            model_meta,
            'last_progressive_view_residual_transport_loss',
            None,
        ),
        getattr(
            model_meta,
            'last_progressive_view_residual_transport_stats',
            {},
        ),
    )


def _get_raw_token_partial_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_raw_token_partial_loss', None),
        getattr(model_meta, 'last_raw_token_partial_stats', {}),
    )


def _get_cfot_state(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return (
        getattr(model_meta, 'last_cfot_loss', None),
        getattr(model_meta, 'last_cfot_stats', {}),
    )


def _get_cfot_center_batch(model):
    model_meta = model.module if hasattr(model, 'module') else model
    return getattr(model_meta, 'last_cfot_center_batch', None)


def PCA(feat, target, num_modalities, group_size=4):
    """Progressive Center Alignment"""
    D = feat.shape[1]
    B = target.shape[0]

    feat_by_modality = feat.reshape(num_modalities, B, D)
    centers = []
    for m in range(num_modalities):
        fm = F.normalize(feat_by_modality[m], dim=1)
        cm = fm.reshape(-1, group_size, D).mean(1)
        cm = F.normalize(cm, dim=1)
        centers.append(cm)

    g_cent = F.normalize(torch.stack(centers, dim=0).mean(0), dim=1).detach()
    loss = sum((center - g_cent).pow(2).sum(1) for center in centers).mean() / num_modalities

    ids = target.reshape(-1, group_size)[:, 0].long()
    return loss, ids, g_cent


class PrototypeBank(nn.Module):
    def __init__(self, num_classes, feat_dim, momentum=0.2, device='cuda'):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.m = momentum
        self.register_buffer('prototypes', torch.zeros(num_classes, feat_dim, device=device))

    @torch.no_grad()
    def update(self, ids_local, gcent_local, ddp=True):
        ids_local = ids_local.to(self.prototypes.device).contiguous()
        gcent_local = gcent_local.to(self.prototypes.device).contiguous()

        if ddp and dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            ids_list = [torch.empty_like(ids_local) for _ in range(world)]
            gcent_list = [torch.empty_like(gcent_local) for _ in range(world)]
            dist.all_gather(ids_list, ids_local)
            dist.all_gather(gcent_list, gcent_local)
            ids_all = torch.cat(ids_list, dim=0)
            gc_all = torch.cat(gcent_list, dim=0)
        else:
            ids_all, gc_all = ids_local, gcent_local

        C, _ = self.prototypes.shape
        proto_sum = torch.zeros_like(self.prototypes)
        proto_count = torch.zeros(C, device=self.prototypes.device)

        proto_sum.index_add_(0, ids_all, gc_all)
        proto_count.index_add_(0, ids_all, torch.ones_like(ids_all, dtype=proto_count.dtype))

        mask = proto_count > 0
        new_centers = torch.zeros_like(self.prototypes)
        new_centers[mask] = proto_sum[mask] / proto_count[mask].unsqueeze(1)
        new_centers = F.normalize(new_centers, dim=1)

        old = self.prototypes[mask]
        upd = F.normalize((1 - self.m) * old + self.m * new_centers[mask], dim=1)
        self.prototypes[mask] = upd


def GPD(feat, target, bank: PrototypeBank, ids, g_cent, num_modalities, tau=0.03):
    """Global Prototype Discrimination"""
    target_rep = target.repeat(num_modalities)
    f = F.normalize(feat, dim=1)
    with torch.no_grad():
        P = bank.prototypes.clone()
        norms = P.norm(dim=1)
        need = norms[ids] < 1e-6
        if need.any():
            P[ids[need]] = g_cent[need]
        P = F.normalize(P, dim=1)

    logits = (f @ P.t()) / tau
    loss = F.cross_entropy(logits, target_rep)
    return loss


def build_gauss_group_ids(cfg, camera_ids, modality_ids, num_modalities):
    """Build Gaussian-alignment group ids for different domain granularities.

    WHU-MARS uses seven cameras. Based on dataset statistics and samples,
    c1-c5 are ground cameras and c6-c7 are aerial cameras. ``camera_ids`` has
    already been shifted to zero-based ids, so ids >= 5 are aerial.
    """
    group = str(cfg.MODEL.GAUSS_ALIGN_GROUP).lower().strip()
    if group == 'camera':
        return camera_ids
    if group == 'view':
        return camera_ids.ge(5).long() + 1
    if group == 'joint':
        view_ids = camera_ids.ge(5).long()
        return (modality_ids - 1) * 2 + view_ids + 1
    return modality_ids


def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loaders,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_querys, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = 'cuda'
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger('transreid.train')
    logger.info('start training')
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], find_unused_parameters=True
            )
            if local_rank == 0:
                torch.set_num_threads(16)
            else:
                torch.set_num_threads(4)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    meter_ls = [AverageMeter() for _ in range(177)]

    evaluator = R1_mAP_eval(
        max_rank=50,
        feat_norm=cfg.TEST.FEAT_NORM,
        reranking=cfg.TEST.RE_RANKING,
        top_k=cfg.TEST.TOP_K_EVAL,
        logger=logger,
    )
    scaler = amp.GradScaler()
    evaluator.evaluate_view_pairs = cfg.TEST.EVAL_VIEW_PAIRS
    model_meta = model.module if hasattr(model, 'module') else model
    backbone_view_consensus = BackboneViewConsensusAnnealer(
        cfg, model_meta, cfg.OUTPUT_DIR
    )
    evidence_sampler = None
    if cfg.EVIDENCE.ENABLED:
        if cfg.EVIDENCE.MODE not in ('observe', 'random', 'guided'):
            raise ValueError('unsupported EVIDENCE.MODE')
        if cfg.EVIDENCE.INTERVAL < 1 or cfg.EVIDENCE.NEGATIVE_CANDIDATES < 8:
            raise ValueError('invalid evidence sampling settings')
        _, evidence_rank, evidence_world = _dist_info()
        evidence_sampler = IdentityEvidenceSampler(cfg, train_loader.dataset, evidence_rank, evidence_world)
        logger.info('Identity evidence mode=%s eligible cells=%s', cfg.EVIDENCE.MODE, evidence_sampler.coverage)
    feat_dim = getattr(model_meta, 'in_planes', 768)
    num_classes = getattr(model_meta, 'num_classes', 500)
    loss_type = cfg.SOLVER.LOSS_TYPE.lower().strip()
    use_aux_modules = loss_type != 'base'
    print(feat_dim, num_classes)
    if use_aux_modules:
        proto_bank = PrototypeBank(
            num_classes=num_classes,
            feat_dim=feat_dim,
            momentum=cfg.MODEL.GPD_MOMENTUM,
            device=device,
        )
    else:
        proto_bank = None

    dvnr = None
    if cfg.MODEL.DVNR_ENABLED:
        metadata = getattr(train_loader.dataset, 'sample_metadata', None)
        if metadata is None:
            raise RuntimeError('DVNR requires stable training sample metadata')
        dvnr = DynamicViewNeighborhoodReconstruction(
            metadata=metadata,
            feature_dim=feat_dim,
            same_view_k=cfg.MODEL.DVNR_SAME_VIEW_K,
            cross_view_k=cfg.MODEL.DVNR_CROSS_VIEW_K,
            temperature=cfg.MODEL.DVNR_TEMPERATURE,
            label_smoothing=cfg.MODEL.DVNR_LABEL_SMOOTHING,
            memory_momentum=cfg.MODEL.DVNR_MEMORY_MOMENTUM,
        )
        logger.info(
            'DVNR enabled: samples=%d, feature_dim=%d, same/cross=%d/%d, '
            'temperature=%.3f, smoothing=%.3f, memory_momentum=%.3f, weight=%.3f',
            dvnr.num_samples,
            dvnr.feature_dim,
            dvnr.same_view_k,
            dvnr.cross_view_k,
            dvnr.temperature,
            dvnr.label_smoothing,
            dvnr.memory_momentum,
            cfg.MODEL.DVNR_LOSS_WEIGHT,
        )

    group_size = cfg.DATALOADER.NUM_INSTANCE
    grad_accum_steps = int(cfg.SOLVER.GRAD_ACCUM_STEPS)
    if grad_accum_steps < 1:
        raise ValueError('SOLVER.GRAD_ACCUM_STEPS must be at least one')
    usable_micro_batches = len(train_loader)
    trailing_micro_batches = usable_micro_batches % grad_accum_steps
    if trailing_micro_batches:
        usable_micro_batches -= trailing_micro_batches
        logger.warning(
            'Dropping %d trailing micro-batch(es) so each optimizer step has %d micro-batches',
            trailing_micro_batches,
            grad_accum_steps,
        )
    if grad_accum_steps > 1:
        logger.info(
            'Gradient accumulation enabled: %d local micro-batches per optimizer step',
            grad_accum_steps,
        )
    resume_path = cfg.SOLVER.RESUME_PATH.strip()
    if not resume_path and cfg.SOLVER.AUTO_RESUME:
        candidate = os.path.join(cfg.OUTPUT_DIR, 'checkpoint_last.pth')
        if os.path.isfile(candidate):
            resume_path = candidate

    completed_epoch = 0
    if resume_path:
        completed_epoch = _load_training_checkpoint(
            resume_path,
            model,
            center_criterion,
            optimizer,
            optimizer_center,
            scheduler,
            scaler,
            proto_bank,
            logger,
            dvnr=dvnr,
            backbone_view_consensus=backbone_view_consensus,
        )

    if completed_epoch and _should_run_validation(cfg, completed_epoch):
        if _read_completed_evaluation(cfg.OUTPUT_DIR) < completed_epoch:
            if local_rank == 0:
                logger.info(
                    'Completing interrupted evaluation for epoch %d',
                    completed_epoch,
                )
            _run_validation(
                cfg,
                model,
                evaluator,
                val_loaders,
                num_querys,
                logger,
                completed_epoch,
            )

    for epoch in range(completed_epoch + 1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        for m in meter_ls:
            m.reset()
        if dvnr is not None:
            dvnr.reset_training_stats()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()
        if hasattr(model_meta, 'start_backbone_view_epoch'):
            model_meta.start_backbone_view_epoch(epoch)
        view_layer_selector = getattr(
            model_meta, 'adaptive_view_layer_selector', None
        )
        if view_layer_selector is not None and local_rank == 0:
            selector_stats = view_layer_selector.stats()
            if selector_stats.get('selector_weights_frozen_at_epoch') == epoch:
                if getattr(
                    model_meta, 'use_transition_view_boundary_selection', False
                ):
                    boundary_layer = int(selector_stats['selected_layer'])
                    if getattr(
                        model_meta, 'use_transition_view_tail_supervision', False
                    ):
                        supervised_layers = tuple(
                            layer for layer in model_meta.backbone_view_loss_layers
                            if layer > boundary_layer
                        )
                        logger.info(
                            'Activated transition-tail BVL at epoch %d: '
                            'boundary layer=%d, supervised layers=%s, stability=%d',
                            epoch,
                            boundary_layer,
                            supervised_layers,
                            int(selector_stats['transition_stability_count']),
                        )
                    else:
                        logger.info(
                            'Activated transition-boundary BVL at epoch %d: '
                            'layer=%d, stability=%d',
                            epoch,
                            boundary_layer,
                            int(selector_stats['transition_stability_count']),
                        )
                else:
                    logger.info(
                        'Frozen soft BVL layer weights at epoch %d: weights=%s, '
                        'EMA utility=%s, max layer=%d, normalized entropy=%.6f',
                        epoch,
                        tuple(
                            round(value, 6)
                            for value in selector_stats['selector_weights']
                        ),
                        tuple(
                            round(float(value), 6)
                            for value in view_layer_selector.ema_utility
                        ),
                        int(selector_stats['selected_layer']),
                        float(selector_stats['selector_weight_entropy']),
                    )
        if cfg.MODEL.CFOT_FREEZE_BN_STATS:
            _freeze_batchnorm_statistics(model)
        update_center_stats = not cfg.MODEL.CFOT_FREEZE_CENTER_STATS
        gauss_w = 1.0
        if epoch <= int(cfg.MODEL.GAUSS_ALIGN_WARMUP_EPOCHS):
            gauss_w = 0.0
        fcrl_warmup_epochs = int(cfg.MODEL.FCRL_WARMUP_EPOCHS)
        fcrl_rampup_epochs = int(cfg.MODEL.FCRL_RAMPUP_EPOCHS)
        if epoch <= fcrl_warmup_epochs:
            fcrl_scale = 0.0
        elif fcrl_rampup_epochs > 0:
            fcrl_scale = min(1.0, float(epoch - fcrl_warmup_epochs) / fcrl_rampup_epochs)
        else:
            fcrl_scale = 1.0
        backbone_view_warmup_epochs = int(cfg.MODEL.BACKBONE_VIEW_LOSS_WARMUP_EPOCHS)
        backbone_view_rampup_epochs = int(cfg.MODEL.BACKBONE_VIEW_LOSS_RAMPUP_EPOCHS)
        if getattr(model_meta, 'use_transition_view_boundary_selection', False):
            selector_stats = view_layer_selector.stats()
            activation_epoch = int(
                selector_stats.get('selector_weights_frozen_at_epoch', 0)
            )
            if not selector_stats.get('selector_weights_frozen') or epoch < activation_epoch:
                backbone_view_scale = 0.0
            elif backbone_view_rampup_epochs > 0:
                backbone_view_scale = min(
                    1.0,
                    float(epoch - activation_epoch + 1)
                    / backbone_view_rampup_epochs,
                )
            else:
                backbone_view_scale = 1.0
        elif epoch <= backbone_view_warmup_epochs:
            backbone_view_scale = 0.0
        elif backbone_view_rampup_epochs > 0:
            backbone_view_scale = min(
                1.0,
                float(epoch - backbone_view_warmup_epochs) / backbone_view_rampup_epochs,
            )
        else:
            backbone_view_scale = 1.0
        relational_warmup_epochs = int(cfg.MODEL.CROSS_VIEW_RELATIONAL_WARMUP_EPOCHS)
        relational_rampup_epochs = int(cfg.MODEL.CROSS_VIEW_RELATIONAL_RAMPUP_EPOCHS)
        if epoch <= relational_warmup_epochs:
            relational_scale = 0.0
        elif relational_rampup_epochs > 0:
            relational_scale = min(
                1.0,
                float(epoch - relational_warmup_epochs) / relational_rampup_epochs,
            )
        else:
            relational_scale = 1.0
        sidecar_warmup_epochs = int(
            cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_WARMUP_EPOCHS
        )
        sidecar_rampup_epochs = int(
            cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_RAMPUP_EPOCHS
        )
        if epoch <= sidecar_warmup_epochs:
            sidecar_scale = 0.0
        elif sidecar_rampup_epochs > 0:
            sidecar_scale = min(
                1.0,
                float(epoch - sidecar_warmup_epochs) / sidecar_rampup_epochs,
            )
        else:
            sidecar_scale = 1.0
        reliability_warmup_epochs = int(
            cfg.MODEL.PATCH_RELIABILITY_WARMUP_EPOCHS
        )
        reliability_rampup_epochs = int(
            cfg.MODEL.PATCH_RELIABILITY_RAMPUP_EPOCHS
        )
        if epoch <= reliability_warmup_epochs:
            patch_reliability_scale = 0.0
        elif reliability_rampup_epochs > 0:
            patch_reliability_scale = min(
                1.0,
                float(epoch - reliability_warmup_epochs)
                / reliability_rampup_epochs,
            )
        else:
            patch_reliability_scale = 1.0
        channel_reliability_warmup_epochs = int(
            cfg.MODEL.CHANNEL_RELIABILITY_WARMUP_EPOCHS
        )
        channel_reliability_rampup_epochs = int(
            cfg.MODEL.CHANNEL_RELIABILITY_RAMPUP_EPOCHS
        )
        if epoch <= channel_reliability_warmup_epochs:
            channel_reliability_scale = 0.0
        elif channel_reliability_rampup_epochs > 0:
            channel_reliability_scale = min(
                1.0,
                float(epoch - channel_reliability_warmup_epochs)
                / channel_reliability_rampup_epochs,
            )
        else:
            channel_reliability_scale = 1.0
        (
            cls_innovation_attention_scale,
            cls_innovation_objective_scale,
        ) = _cls_innovation_schedule(cfg, epoch)
        patch_view_warmup_epochs = int(
            cfg.MODEL.PATCH_VIEW_ROUTER_WARMUP_EPOCHS
        )
        patch_view_rampup_epochs = int(
            cfg.MODEL.PATCH_VIEW_ROUTER_RAMPUP_EPOCHS
        )
        if epoch <= patch_view_warmup_epochs:
            patch_view_router_scale = 0.0
        elif patch_view_rampup_epochs > 0:
            patch_view_router_scale = min(
                1.0,
                float(epoch - patch_view_warmup_epochs)
                / patch_view_rampup_epochs,
            )
        else:
            patch_view_router_scale = 1.0
        raw_token_warmup_epochs = int(
            cfg.MODEL.RAW_TOKEN_PARTIAL_WARMUP_EPOCHS
        )
        raw_token_rampup_epochs = int(
            cfg.MODEL.RAW_TOKEN_PARTIAL_RAMPUP_EPOCHS
        )
        if epoch <= raw_token_warmup_epochs:
            raw_token_scale = 0.0
        elif raw_token_rampup_epochs > 0:
            raw_token_scale = min(
                1.0,
                float(epoch - raw_token_warmup_epochs) / raw_token_rampup_epochs,
            )
        else:
            raw_token_scale = 1.0
        cfot_warmup_epochs = int(cfg.MODEL.CFOT_WARMUP_EPOCHS)
        cfot_rampup_epochs = int(cfg.MODEL.CFOT_RAMPUP_EPOCHS)
        if epoch <= cfot_warmup_epochs:
            cfot_scale = 0.0
        elif cfot_rampup_epochs > 0:
            cfot_scale = min(
                1.0,
                float(epoch - cfot_warmup_epochs) / cfot_rampup_epochs,
            )
        else:
            cfot_scale = 1.0
        ccpc_warmup_epochs = int(cfg.MODEL.CFOT_CCPC_WARMUP_EPOCHS)
        ccpc_rampup_epochs = int(cfg.MODEL.CFOT_CCPC_RAMPUP_EPOCHS)
        if epoch <= ccpc_warmup_epochs:
            ccpc_scale = 0.0
        elif ccpc_rampup_epochs > 0:
            ccpc_scale = min(
                1.0,
                float(epoch - ccpc_warmup_epochs) / ccpc_rampup_epochs,
            )
        else:
            ccpc_scale = 1.0
        dccpc_warmup_epochs = int(cfg.MODEL.CFOT_DCCPC_WARMUP_EPOCHS)
        dccpc_rampup_epochs = int(cfg.MODEL.CFOT_DCCPC_RAMPUP_EPOCHS)
        if epoch <= dccpc_warmup_epochs:
            dccpc_scale = 0.0
        elif dccpc_rampup_epochs > 0:
            dccpc_scale = min(
                1.0,
                float(epoch - dccpc_warmup_epochs) / dccpc_rampup_epochs,
            )
        else:
            dccpc_scale = 1.0
        smd_warmup_epochs = int(cfg.MODEL.CFOT_SMD_WARMUP_EPOCHS)
        smd_rampup_epochs = int(cfg.MODEL.CFOT_SMD_RAMPUP_EPOCHS)
        if epoch <= smd_warmup_epochs:
            smd_scale = 0.0
        elif smd_rampup_epochs > 0:
            smd_scale = min(
                1.0,
                float(epoch - smd_warmup_epochs) / smd_rampup_epochs,
            )
        else:
            smd_scale = 1.0
        eigc_warmup_epochs = int(cfg.MODEL.CFOT_EIGC_WARMUP_EPOCHS)
        eigc_rampup_epochs = int(cfg.MODEL.CFOT_EIGC_RAMPUP_EPOCHS)
        if epoch <= eigc_warmup_epochs:
            eigc_scale = 0.0
        elif eigc_rampup_epochs > 0:
            eigc_scale = min(
                1.0,
                float(epoch - eigc_warmup_epochs) / eigc_rampup_epochs,
            )
        else:
            eigc_scale = 1.0

        n_iter = 0
        optimizer.zero_grad()
        optimizer_center.zero_grad()
        pending_proto_ids = []
        pending_proto_centers = []
        pending_center_batches = []
        for n_iter, batch in enumerate(train_loader):
            if n_iter >= usable_micro_batches:
                break
            if len(batch) == 4:
                imgs, vid, camids, sample_ids_by_modality = batch
            else:
                imgs, vid, camids = batch
                sample_ids_by_modality = None
            imgs = [img.to(device) for img in imgs]
            camids = [cam.to(device) for cam in camids]
            target = vid.to(device)

            num_modalities = len(imgs)
            target_rep = target.repeat(num_modalities)
            modality_ids = torch.cat([
                torch.full_like(target, m + 1) for m in range(num_modalities)
            ], dim=0)
            camera_ids = torch.cat(camids, dim=0)
            sample_ids = None
            if sample_ids_by_modality is not None:
                sample_ids = torch.cat(
                    [value.to(device) for value in sample_ids_by_modality], dim=0
                )
            if dvnr is not None and sample_ids is None:
                raise RuntimeError('DVNR requires stable sample IDs from the dataloader')
            gauss_group_ids = build_gauss_group_ids(
                cfg,
                camera_ids,
                modality_ids,
                num_modalities,
            )

            backbone_view_consensus.arm(epoch, n_iter)

            evidence_pack = evidence_sampler.make(epoch, n_iter) if evidence_sampler is not None else None

            with amp.autocast(enabled=True):
                outputs = model(
                    imgs, target, camids,
                    cfot_ccpc_scale=ccpc_scale, cfot_dccpc_scale=dccpc_scale,
                    cfot_smd_scale=smd_scale, cfot_eigc_scale=eigc_scale,
                    cfot_update_center_align=(grad_accum_steps == 1 and update_center_stats),
                    patch_reliability_scale=patch_reliability_scale,
                    channel_reliability_scale=channel_reliability_scale,
                    patch_view_router_scale=patch_view_router_scale,
                    cls_innovation_attention_scale=cls_innovation_attention_scale,
                    transition_residual_gate_scale=backbone_view_scale,
                    progressive_view_residual_transport_scale=backbone_view_scale,
                    return_cfot_loss=True, identity_evidence_pack=evidence_pack,
                )
                identity_evidence_loss = outputs[-1] if evidence_pack is not None else None
                if evidence_pack is not None:
                    outputs = outputs[:-1]
                (
                    cls_score,
                    global_feat,
                    feat,
                    fcrl_loss,
                    cfot_loss,
                    returned_patch_reliability_loss,
                    returned_patch_view_router_loss,
                    returned_cls_innovation_attention_loss,
                    returned_channel_reliability_loss,
                    returned_view_orthogonal_token_loss,
                    returned_cross_view_evidence_token_loss,
                ) = outputs
                fcrl_stats = _get_fcrl_stats(model)
                backbone_view_loss, backbone_view_stats = _get_backbone_view_state(model)
                consensus_scale = backbone_view_consensus.scale
                if backbone_view_consensus.enabled:
                    consensus_scale = backbone_view_consensus.update(
                        epoch,
                        n_iter,
                        target_rep,
                        modality_ids - 1,
                        camera_ids.ge(5).long(),
                        logger,
                    )
                relational_loss, relational_stats = _get_cross_view_relational_state(model)
                sidecar_loss, sidecar_stats = _get_progressive_view_sidecar_state(model)
                view_query_stats = _get_view_cls_query_routing_stats(model)
                _, patch_reliability_stats = (
                    _get_patch_reliability_state(model)
                )
                patch_reliability_loss = returned_patch_reliability_loss
                _, channel_reliability_stats = (
                    _get_channel_reliability_state(model)
                )
                channel_reliability_loss = (
                    returned_channel_reliability_loss
                )
                _, view_orthogonal_token_stats = (
                    _get_view_orthogonal_token_state(model)
                )
                view_orthogonal_token_loss = (
                    returned_view_orthogonal_token_loss
                )
                _, cross_view_evidence_token_stats = (
                    _get_cross_view_evidence_token_state(model)
                )
                cross_view_evidence_token_loss = (
                    returned_cross_view_evidence_token_loss
                )
                _, cls_innovation_attention_stats = (
                    _get_cls_innovation_attention_state(model)
                )
                cls_innovation_attention_loss = (
                    returned_cls_innovation_attention_loss
                )
                _, patch_view_router_stats = (
                    _get_patch_view_router_state(model)
                )
                patch_view_router_loss = returned_patch_view_router_loss
                (
                    progressive_view_coordinate_loss,
                    progressive_view_coordinate_stats,
                ) = _get_progressive_view_coordinate_state(model)
                (
                    progressive_view_residual_transport_loss,
                    progressive_view_residual_transport_stats,
                ) = _get_progressive_view_residual_transport_state(model)
                raw_token_partial_loss, raw_token_partial_stats = (
                    _get_raw_token_partial_state(model)
                )
                _, cfot_stats = _get_cfot_state(model)
                center_batch = _get_cfot_center_batch(model)
                if fcrl_loss is not None and fcrl_scale != 1.0:
                    fcrl_loss = fcrl_loss * fcrl_scale

                loss, il, tl, gl = loss_fn(
                    cls_score,
                    global_feat,
                    target_rep,
                    gauss_group_ids,
                    gauss_w,
                    fcrl_loss,
                )
                if dvnr is not None:
                    dvnr_loss, _ = dvnr.loss(global_feat, sample_ids)
                    loss = loss + cfg.MODEL.DVNR_LOSS_WEIGHT * dvnr_loss
                if cfot_loss is not None:
                    loss = loss + (
                        cfg.MODEL.CFOT_LOSS_WEIGHT
                        * cfot_scale
                        * cfot_loss
                    )
                if backbone_view_loss is not None:
                    loss = loss + (
                        cfg.MODEL.BACKBONE_VIEW_LOSS_WEIGHT
                        * backbone_view_scale
                        * consensus_scale
                        * backbone_view_loss
                    )
                if relational_loss is not None:
                    loss = loss + (
                        cfg.MODEL.CROSS_VIEW_RELATIONAL_LOSS_WEIGHT
                        * relational_scale
                        * relational_loss
                    )
                if sidecar_loss is not None:
                    loss = loss + (
                        cfg.MODEL.PROGRESSIVE_VIEW_SIDECAR_LOSS_WEIGHT
                        * sidecar_scale
                        * sidecar_loss
                    )
                if patch_reliability_loss is not None:
                    loss = loss + (
                        cfg.MODEL.PATCH_RELIABILITY_LOSS_WEIGHT
                        * patch_reliability_loss
                    )
                if channel_reliability_loss is not None:
                    loss = loss + (
                        cfg.MODEL.CHANNEL_RELIABILITY_LOSS_WEIGHT
                        * channel_reliability_loss
                    )
                if view_orthogonal_token_loss is not None:
                    loss = loss + (
                        cfg.MODEL.VIEW_ORTHOGONAL_TOKEN_LOSS_WEIGHT
                        * view_orthogonal_token_loss
                    )
                if cross_view_evidence_token_loss is not None:
                    loss = loss + (
                        cfg.MODEL.CROSS_VIEW_EVIDENCE_TOKEN_LOSS_WEIGHT
                        * cross_view_evidence_token_loss
                    )
                if cls_innovation_attention_loss is not None:
                    loss = loss + (
                        cfg.MODEL.CLS_INNOVATION_LOSS_WEIGHT
                        * cls_innovation_objective_scale
                        * cls_innovation_attention_loss
                    )
                if patch_view_router_loss is not None:
                    loss = loss + (
                        cfg.MODEL.PATCH_VIEW_ROUTER_VIEW_LOSS_WEIGHT
                        * patch_view_router_loss
                    )
                if progressive_view_coordinate_loss is not None:
                    loss = loss + (
                        cfg.MODEL.PROGRESSIVE_VIEW_COORDINATE_REG_LOSS_WEIGHT
                        * progressive_view_coordinate_loss
                    )
                if progressive_view_residual_transport_loss is not None:
                    loss = loss + (
                        cfg.MODEL.PROGRESSIVE_VIEW_RESIDUAL_TRANSPORT_LOSS_WEIGHT
                        * backbone_view_scale
                        * progressive_view_residual_transport_loss
                    )
                if raw_token_partial_loss is not None:
                    loss = loss + (
                        cfg.MODEL.RAW_TOKEN_PARTIAL_LOSS_WEIGHT
                        * raw_token_scale
                        * raw_token_partial_loss
                    )
                meter_ls[0].update(il.item(), target_rep.shape[0])
                meter_ls[1].update(tl.item(), target_rep.shape[0])
                meter_ls[4].update(gl.item(), target_rep.shape[0])
                if fcrl_loss is not None:
                    meter_ls[5].update(_meter_value(fcrl_loss), target_rep.shape[0])
                    meter_ls[6].update(_meter_value(fcrl_stats.get('high_pos_pairs')), 1)
                    meter_ls[7].update(_meter_value(fcrl_stats.get('high_valid_anchors')), 1)
                if backbone_view_loss is not None:
                    meter_ls[74].update(_meter_value(backbone_view_loss), target_rep.shape[0])
                    meter_ls[75].update(_meter_value(backbone_view_stats.get('prototype_pairs')), 1)
                    meter_ls[76].update(_meter_value(backbone_view_stats.get('active_modalities')), 1)
                    meter_ls[77].update(_meter_value(backbone_view_stats.get('positive_similarity')), 1)
                    meter_ls[78].update(_meter_value(backbone_view_stats.get('negative_similarity')), 1)
                    meter_ls[85].update(_meter_value(backbone_view_stats.get('selected_layer')), 1)
                    meter_ls[86].update(_meter_value(backbone_view_stats.get('selector_utility')), 1)
                    meter_ls[87].update(_meter_value(backbone_view_stats.get('selector_reliability')), 1)
                    meter_ls[88].update(_meter_value(backbone_view_stats.get('selector_view_gap')), 1)
                    meter_ls[89].update(_meter_value(backbone_view_stats.get('selector_updates')), 1)
                    meter_ls[102].update(
                        _meter_value(
                            backbone_view_stats.get('canonical_residual_norm')
                        ), 1
                    )
                    meter_ls[103].update(
                        _meter_value(
                            backbone_view_stats.get(
                                'canonical_max_residual_norm'
                            )
                        ), 1
                    )
                    meter_ls[104].update(
                        _meter_value(
                            backbone_view_stats.get(
                                'canonical_attention_entropy'
                            )
                        ), 1
                    )
                    meter_ls[105].update(
                        _meter_value(
                            backbone_view_stats.get('canonical_view_dropout')
                        ), 1
                    )
                    meter_ls[106].update(
                        _meter_value(
                            backbone_view_stats.get(
                                'canonical_attention_max_probability'
                            )
                        ), 1
                    )
                    meter_ls[107].update(
                        _meter_value(
                            backbone_view_stats.get(
                                'canonical_effective_patch_count'
                            )
                        ), 1
                    )
                    meter_ls[108].update(
                        _meter_value(
                            backbone_view_stats.get('canonical_query_overlap')
                        ), 1
                    )
                    meter_ls[109].update(
                        _meter_value(
                            backbone_view_stats.get('canonical_logit_std')
                        ), 1
                    )
                if patch_reliability_loss is not None:
                    meter_ls[110].update(
                        _meter_value(patch_reliability_loss), target_rep.shape[0]
                    )
                    meter_ls[111].update(
                        _meter_value(
                            patch_reliability_stats.get('visible_probability')
                        ), 1
                    )
                    meter_ls[112].update(
                        _meter_value(
                            patch_reliability_stats.get('occluded_probability')
                        ), 1
                    )
                    meter_ls[113].update(
                        _meter_value(
                            patch_reliability_stats.get('probability_std')
                        ), 1
                    )
                    meter_ls[114].update(
                        _meter_value(
                            patch_reliability_stats.get('attention_bias_abs')
                        ), 1
                    )
                    meter_ls[115].update(patch_reliability_scale, 1)
                if raw_token_partial_loss is not None:
                    meter_ls[116].update(
                        _meter_value(raw_token_partial_loss), target_rep.shape[0]
                    )
                    meter_ls[117].update(
                        _meter_value(raw_token_partial_stats.get('anchors')), 1
                    )
                    meter_ls[118].update(
                        _meter_value(raw_token_partial_stats.get('positive_distance')), 1
                    )
                    meter_ls[119].update(
                        _meter_value(raw_token_partial_stats.get('negative_distance')), 1
                    )
                    meter_ls[120].update(
                        _meter_value(raw_token_partial_stats.get('margin')), 1
                    )
                    meter_ls[121].update(raw_token_scale, 1)
                    meter_ls[122].update(
                        _meter_value(raw_token_partial_stats.get('token_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[123].update(
                        _meter_value(
                            raw_token_partial_stats.get('cls_distill_loss')
                        ), 1
                    )
                    meter_ls[124].update(
                        _meter_value(raw_token_partial_stats.get('cls_margin')), 1
                    )
                    meter_ls[125].update(
                        _meter_value(
                            raw_token_partial_stats.get('teacher_confidence')
                        ), 1
                    )
                    meter_ls[126].update(
                        _meter_value(
                            raw_token_partial_stats.get('reliable_fraction')
                        ), 1
                    )
                if patch_view_router_loss is not None:
                    meter_ls[127].update(
                        _meter_value(patch_view_router_loss), target_rep.shape[0]
                    )
                    meter_ls[128].update(
                        _meter_value(patch_view_router_stats.get('view_accuracy')), 1
                    )
                    meter_ls[129].update(
                        _meter_value(patch_view_router_stats.get('gate_mean')), 1
                    )
                    meter_ls[130].update(
                        _meter_value(patch_view_router_stats.get('gate_std')), 1
                    )
                    meter_ls[131].update(
                        _meter_value(patch_view_router_stats.get('strength_mean')), 1
                    )
                    meter_ls[132].update(
                        _meter_value(patch_view_router_stats.get('residual_ratio')), 1
                    )
                    meter_ls[133].update(
                        _meter_value(
                            patch_view_router_stats.get('layer_strength_mean')
                        ), 1
                    )
                    meter_ls[134].update(
                        _meter_value(patch_view_router_stats.get('map_displacement')), 1
                    )
                    meter_ls[135].update(patch_view_router_scale, 1)
                if cls_innovation_attention_loss is not None:
                    meter_ls[136].update(
                        _meter_value(cls_innovation_attention_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[137].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('prediction_loss')
                        ), 1
                    )
                    meter_ls[138].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('cross_view_loss')
                        ), 1
                    )
                    meter_ls[139].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('cross_view_anchors')
                        ), 1
                    )
                    meter_ls[140].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('gate_mean')
                        ), 1
                    )
                    meter_ls[141].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('gate_std')
                        ), 1
                    )
                    meter_ls[142].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('attention_bias_abs')
                        ), 1
                    )
                    meter_ls[143].update(
                        _meter_value(
                            cls_innovation_attention_stats.get('innovation_norm')
                        ), 1
                    )
                    meter_ls[144].update(cls_innovation_attention_scale, 1)
                if progressive_view_coordinate_loss is not None:
                    meter_ls[145].update(
                        _meter_value(progressive_view_coordinate_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[146].update(
                        _meter_value(
                            progressive_view_coordinate_stats.get('offset_rms')
                        ), 1
                    )
                    meter_ls[147].update(
                        _meter_value(
                            progressive_view_coordinate_stats.get('offset_max')
                        ), 1
                    )
                    meter_ls[148].update(
                        _meter_value(
                            progressive_view_coordinate_stats.get(
                                'attention_bias_abs'
                            )
                        ), 1
                    )
                    meter_ls[149].update(
                        _meter_value(
                            progressive_view_coordinate_stats.get(
                                'layer_strength_abs_mean'
                            )
                        ), 1
                    )
                    meter_ls[150].update(
                        _meter_value(
                            progressive_view_coordinate_stats.get('active_layers')
                        ), 1
                    )
                if channel_reliability_loss is not None:
                    meter_ls[151].update(
                        _meter_value(channel_reliability_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[152].update(
                        _meter_value(
                            channel_reliability_stats.get('valid_samples')
                        ), 1
                    )
                    meter_ls[153].update(
                        _meter_value(
                            channel_reliability_stats.get('reliability_mean')
                        ), 1
                    )
                    meter_ls[154].update(
                        _meter_value(
                            channel_reliability_stats.get('reliability_std')
                        ), 1
                    )
                    meter_ls[155].update(
                        _meter_value(
                            channel_reliability_stats.get('target_std')
                        ), 1
                    )
                    meter_ls[156].update(
                        _meter_value(
                            channel_reliability_stats.get(
                                'feature_relative_change'
                            )
                        ), 1
                    )
                    meter_ls[157].update(channel_reliability_scale, 1)
                if view_orthogonal_token_loss is not None:
                    meter_ls[158].update(
                        _meter_value(view_orthogonal_token_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[159].update(
                        _meter_value(
                            view_orthogonal_token_stats.get('view_accuracy')
                        ), 1
                    )
                    meter_ls[160].update(
                        _meter_value(
                            view_orthogonal_token_stats.get('raw_abs_cosine')
                        ), 1
                    )
                    meter_ls[161].update(
                        _meter_value(
                            view_orthogonal_token_stats.get(
                                'removed_relative_norm'
                            )
                        ), 1
                    )
                    meter_ls[162].update(
                        _meter_value(
                            view_orthogonal_token_stats.get('post_abs_inner')
                        ), 1
                    )
                    meter_ls[163].update(
                        _meter_value(
                            view_orthogonal_token_stats.get('view_token_norm')
                        ), 1
                    )
                if cross_view_evidence_token_loss is not None:
                    meter_ls[164].update(
                        _meter_value(cross_view_evidence_token_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[165].update(
                        _meter_value(
                            cross_view_evidence_token_stats.get(
                                'cross_view_anchors'
                            )
                        ), 1
                    )
                    meter_ls[166].update(
                        _meter_value(
                            cross_view_evidence_token_stats.get(
                                'positive_similarity'
                            )
                        ), 1
                    )
                    meter_ls[167].update(
                        _meter_value(
                            cross_view_evidence_token_stats.get(
                                'hard_negative_similarity'
                            )
                        ), 1
                    )
                    meter_ls[168].update(
                        _meter_value(
                            cross_view_evidence_token_stats.get(
                                'cls_evidence_abs_cosine'
                            )
                        ), 1
                    )
                    meter_ls[169].update(
                        _meter_value(
                            cross_view_evidence_token_stats.get(
                                'evidence_token_norm'
                            )
                        ), 1
                    )
                if relational_loss is not None:
                    meter_ls[79].update(_meter_value(relational_loss), target_rep.shape[0])
                    meter_ls[80].update(_meter_value(relational_stats.get('participating_pairs')), 1)
                    meter_ls[81].update(_meter_value(relational_stats.get('active_modalities')), 1)
                    meter_ls[82].update(_meter_value(relational_stats.get('mean_weight')), 1)
                    meter_ls[83].update(_meter_value(relational_stats.get('positive_similarity')), 1)
                    meter_ls[84].update(_meter_value(relational_stats.get('hard_negative_similarity')), 1)
                if progressive_view_residual_transport_loss is not None:
                    meter_ls[170].update(
                        _meter_value(progressive_view_residual_transport_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[171].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'prototype_pairs'
                            )
                        ), 1
                    )
                    meter_ls[172].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'native_similarity'
                            )
                        ), 1
                    )
                    meter_ls[173].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'transported_similarity'
                            )
                        ), 1
                    )
                    meter_ls[174].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'map_displacement'
                            )
                        ), 1
                    )
                    meter_ls[175].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'norm_relative_error'
                            )
                        ), 1
                    )
                    meter_ls[176].update(
                        _meter_value(
                            progressive_view_residual_transport_stats.get(
                                'angular_shift'
                            )
                        ), 1
                    )
                if sidecar_loss is not None:
                    meter_ls[90].update(_meter_value(sidecar_loss), target_rep.shape[0])
                    meter_ls[91].update(_meter_value(sidecar_stats.get('prototype_pairs')), 1)
                    meter_ls[92].update(_meter_value(sidecar_stats.get('active_modalities')), 1)
                    meter_ls[93].update(_meter_value(sidecar_stats.get('positive_similarity')), 1)
                    meter_ls[94].update(_meter_value(sidecar_stats.get('negative_similarity')), 1)
                    meter_ls[95].update(_meter_value(sidecar_stats.get('relative_norm')), 1)
                    meter_ls[96].update(_meter_value(sidecar_stats.get('max_relative_norm')), 1)
                if view_query_stats:
                    meter_ls[97].update(_meter_value(view_query_stats.get('gate_mean')), 1)
                    meter_ls[98].update(_meter_value(view_query_stats.get('gate_max')), 1)
                    meter_ls[99].update(_meter_value(view_query_stats.get('angular_shift')), 1)
                    meter_ls[100].update(_meter_value(view_query_stats.get('tangent_relative_norm')), 1)
                    meter_ls[101].update(_meter_value(view_query_stats.get('view_dropout_fraction')), 1)
                if cfot_loss is not None:
                    meter_ls[8].update(
                        _meter_value(cfot_loss),
                        target_rep.shape[0],
                    )
                    meter_ls[9].update(
                        _meter_value(cfot_stats.get('consistency_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[10].update(
                        _meter_value(cfot_stats.get('transport_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[11].update(
                        _meter_value(cfot_stats.get('commutator_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[12].update(
                        _meter_value(cfot_stats.get('tir_residual_penalty')),
                        target_rep.shape[0],
                    )
                    meter_ls[13].update(
                        _meter_value(cfot_stats.get('tir_residual_norm')),
                        target_rep.shape[0],
                    )
                    meter_ls[14].update(
                        _meter_value(cfot_stats.get('tir_rgb_align_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[15].update(
                        _meter_value(cfot_stats.get('tir_nir_align_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[16].update(
                        _meter_value(cfot_stats.get('interaction_penalty')),
                        target_rep.shape[0],
                    )
                    meter_ls[17].update(
                        _meter_value(cfot_stats.get('interaction_norm')),
                        target_rep.shape[0],
                    )
                    meter_ls[18].update(
                        _meter_value(cfot_stats.get('tir_hard_contrast_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[19].update(
                        _meter_value(cfot_stats.get('tir_hard_pos_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[20].update(
                        _meter_value(cfot_stats.get('tir_hard_neg_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[21].update(
                        _meter_value(cfot_stats.get('tir_hard_anchors')),
                        1,
                    )
                    meter_ls[22].update(
                        _meter_value(cfot_stats.get('tir_teacher_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[23].update(
                        _meter_value(cfot_stats.get('tir_teacher_anchors')),
                        1,
                    )
                    meter_ls[24].update(
                        _meter_value(cfot_stats.get('ccpc_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[25].update(
                        _meter_value(cfot_stats.get('ccpc_pos_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[26].update(
                        _meter_value(cfot_stats.get('ccpc_neg_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[27].update(
                        _meter_value(cfot_stats.get('ccpc_anchors')),
                        1,
                    )
                    meter_ls[28].update(
                        _meter_value(cfot_stats.get('ccpc_queue_count')),
                        1,
                    )
                    meter_ls[29].update(
                        _meter_value(cfot_stats.get('dccpc_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[30].update(
                        _meter_value(cfot_stats.get('dccpc_pos_mass')),
                        target_rep.shape[0],
                    )
                    meter_ls[31].update(
                        _meter_value(cfot_stats.get('dccpc_neg_mass')),
                        target_rep.shape[0],
                    )
                    meter_ls[32].update(
                        _meter_value(cfot_stats.get('dccpc_anchors')),
                        1,
                    )
                    meter_ls[33].update(
                        _meter_value(cfot_stats.get('dccpc_graph_count')),
                        1,
                    )
                    meter_ls[34].update(
                        _meter_value(cfot_stats.get('dccpc_scale')),
                        1,
                    )
                    meter_ls[35].update(
                        _meter_value(cfot_stats.get('smd_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[36].update(
                        _meter_value(cfot_stats.get('smd_teacher_entropy')),
                        target_rep.shape[0],
                    )
                    meter_ls[37].update(
                        _meter_value(cfot_stats.get('smd_student_entropy')),
                        target_rep.shape[0],
                    )
                    meter_ls[38].update(
                        _meter_value(cfot_stats.get('smd_distribution_l1')),
                        target_rep.shape[0],
                    )
                    meter_ls[39].update(
                        _meter_value(cfot_stats.get('smd_anchors')),
                        1,
                    )
                    meter_ls[40].update(
                        _meter_value(cfot_stats.get('smd_queue_count')),
                        1,
                    )
                    meter_ls[41].update(
                        _meter_value(cfot_stats.get('smd_scale')),
                        1,
                    )
                    meter_ls[42].update(
                        _meter_value(cfot_stats.get('eigc_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[43].update(
                        _meter_value(cfot_stats.get('eigc_pos_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[44].update(
                        _meter_value(cfot_stats.get('eigc_hard_neg_sim')),
                        target_rep.shape[0],
                    )
                    meter_ls[45].update(
                        _meter_value(cfot_stats.get('eigc_teacher_pos_entropy')),
                        target_rep.shape[0],
                    )
                    meter_ls[46].update(
                        _meter_value(cfot_stats.get('eigc_student_pos_entropy')),
                        target_rep.shape[0],
                    )
                    meter_ls[47].update(
                        _meter_value(cfot_stats.get('eigc_matched_temperature')),
                        target_rep.shape[0],
                    )
                    meter_ls[48].update(
                        _meter_value(cfot_stats.get('eigc_anchors')),
                        1,
                    )
                    meter_ls[49].update(
                        _meter_value(cfot_stats.get('eigc_positive_count')),
                        1,
                    )
                    meter_ls[50].update(
                        _meter_value(cfot_stats.get('eigc_queue_count')),
                        1,
                    )
                    meter_ls[51].update(
                        _meter_value(cfot_stats.get('eigc_scale')),
                        1,
                    )
                    meter_ls[52].update(
                        _meter_value(cfot_stats.get('spd_abs_log_scale')),
                        1,
                    )
                    meter_ls[53].update(
                        _meter_value(cfot_stats.get('spd_max_abs_log_scale')),
                        1,
                    )
                    meter_ls[54].update(
                        _meter_value(cfot_stats.get('spd_min_eigenvalue')),
                        1,
                    )
                    meter_ls[55].update(
                        _meter_value(cfot_stats.get('spd_max_eigenvalue')),
                        1,
                    )
                    meter_ls[56].update(
                        _meter_value(cfot_stats.get('spd_condition')),
                        1,
                    )
                    meter_ls[57].update(
                        _meter_value(cfot_stats.get('tcr_penalty')),
                        target_rep.shape[0],
                    )
                    meter_ls[58].update(
                        _meter_value(cfot_stats.get('tcr_relative_norm')),
                        target_rep.shape[0],
                    )
                    meter_ls[59].update(
                        _meter_value(cfot_stats.get('tcr_angular_shift')),
                        target_rep.shape[0],
                    )
                    meter_ls[60].update(
                        _meter_value(cfot_stats.get('tcr_tangency_error')),
                        target_rep.shape[0],
                    )
                    meter_ls[61].update(
                        _meter_value(cfot_stats.get('tcr_max_angular_shift')),
                        target_rep.shape[0],
                    )
                    meter_ls[62].update(
                        _meter_value(cfot_stats.get('cim_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[63].update(
                        _meter_value(cfot_stats.get('cim_base_margin')),
                        target_rep.shape[0],
                    )
                    meter_ls[64].update(
                        _meter_value(cfot_stats.get('cim_refined_margin')),
                        target_rep.shape[0],
                    )
                    meter_ls[65].update(
                        _meter_value(cfot_stats.get('cim_margin_gain')),
                        target_rep.shape[0],
                    )
                    meter_ls[66].update(
                        _meter_value(cfot_stats.get('cim_anchors')),
                        1,
                    )
                    meter_ls[67].update(
                        _meter_value(cfot_stats.get('imc_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[68].update(
                        _meter_value(cfot_stats.get('imc_connection_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[69].update(
                        _meter_value(cfot_stats.get('imc_leakage_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[70].update(
                        _meter_value(cfot_stats.get('imc_isometry_loss')),
                        target_rep.shape[0],
                    )
                    meter_ls[71].update(
                        _meter_value(cfot_stats.get('imc_anchors')),
                        1,
                    )
                    meter_ls[72].update(
                        _meter_value(cfot_stats.get('canonical_mlp_relative_norm')),
                        target_rep.shape[0],
                    )
                    meter_ls[73].update(
                        _meter_value(cfot_stats.get('canonical_mlp_angular_shift')),
                        target_rep.shape[0],
                    )

                if use_aux_modules:
                    loss_pca, ids, g_cent = PCA(
                        global_feat,
                        target,
                        num_modalities=num_modalities,
                        group_size=group_size,
                    )
                    meter_ls[2].update(loss_pca.item(), max(1, target.shape[0] // group_size))

                    loss_gpd = GPD(
                        global_feat,
                        target,
                        proto_bank,
                        ids,
                        g_cent,
                        num_modalities=num_modalities,
                        tau=0.03,
                    )
                    meter_ls[3].update(loss_gpd.item(), max(1, target.shape[0] // group_size))

                    if 'pca' in loss_type:
                        loss += loss_pca * cfg.MODEL.PCA_LOSS_WEIGHT
                    if 'gpd' in loss_type:
                        loss += loss_gpd

                    if grad_accum_steps > 1:
                        pending_proto_ids.append(ids.detach())
                        pending_proto_centers.append(g_cent.detach())
                if center_batch is not None:
                    pending_center_batches.append(center_batch)
                if identity_evidence_loss is not None:
                    loss = loss + cfg.EVIDENCE.LOSS_WEIGHT * identity_evidence_loss

            scaler.scale(loss / grad_accum_steps).backward()
            if evidence_pack is not None:
                evidence_stats = model_meta.last_identity_evidence_stats
                # The feature hook sees scaled loss gradients during AMP.
                if 'cls_gradient_norm' in evidence_stats:
                    evidence_stats['cls_gradient_norm'] /= scaler.get_scale()
                evidence_sampler.record(evidence_stats)
            if dvnr is not None:
                dvnr.update_memory(global_feat.detach(), sample_ids)
            is_optimizer_step = (n_iter + 1) % grad_accum_steps == 0
            if is_optimizer_step:
                if pending_center_batches and update_center_stats:
                    model_meta.update_cfot_center_alignment(pending_center_batches)
                    pending_center_batches.clear()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                if use_aux_modules:
                    with torch.no_grad():
                        if grad_accum_steps == 1:
                            proto_bank.update(ids, g_cent, ddp=cfg.MODEL.DIST_TRAIN)
                        else:
                            proto_bank.update(
                                torch.cat(pending_proto_ids, dim=0),
                                torch.cat(pending_proto_centers, dim=0),
                                ddp=cfg.MODEL.DIST_TRAIN,
                            )
                            pending_proto_ids.clear()
                            pending_proto_centers.clear()
                optimizer.zero_grad()
                optimizer_center.zero_grad()

            acc = (cls_score.max(1)[1] == target_rep).float().mean()
            loss_meter.update(loss.item(), target.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()

            if (n_iter + 1) % log_period == 0:
                logger.info(
                    'Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}'.format(
                        epoch,
                        (n_iter + 1),
                        usable_micro_batches,
                        loss_meter.avg,
                        acc_meter.avg,
                        scheduler._get_lr(epoch)[0],
                    )
                )
                metrics = [f'{m.avg:.3f}' for m in meter_ls]
                metrics_str = ', '.join(metrics)
                logger.info(
                    'Epoch[{}] ID,TRI,PCA,GPD,GAUSS,FCRL,FCRL_pairs,'
                    'FCRL_anchors,CFOT,CFOT_cons,CFOT_trans,CFOT_comm,'
                    'CFOT_tir_resid,CFOT_tir_resnorm,CFOT_tir_rgb,CFOT_tir_nir,'
                    'CFOT_interact,CFOT_interact_norm,CFOT_tir_hard,'
                    'CFOT_tir_hard_pos,CFOT_tir_hard_neg,CFOT_tir_hard_anchors,'
                    'CFOT_tir_teacher,CFOT_tir_teacher_anchors,CFOT_ccpc,'
                    'CFOT_ccpc_pos,CFOT_ccpc_neg,CFOT_ccpc_anchors,'
                    'CFOT_ccpc_queue,CFOT_dccpc,CFOT_dccpc_posmass,'
                    'CFOT_dccpc_negmass,CFOT_dccpc_anchors,'
                    'CFOT_dccpc_graph,CFOT_dccpc_scale,CFOT_smd,'
                    'CFOT_smd_teacher_H,CFOT_smd_student_H,CFOT_smd_l1,'
                    'CFOT_smd_anchors,CFOT_smd_queue,CFOT_smd_scale,CFOT_eigc,'
                    'CFOT_eigc_pos,CFOT_eigc_hardneg,CFOT_eigc_teacher_H,'
                    'CFOT_eigc_student_H,CFOT_eigc_temp,CFOT_eigc_anchors,'
                     'CFOT_eigc_pos_count,CFOT_eigc_queue,CFOT_eigc_scale,'
                     'CFOT_spd_abslog,CFOT_spd_maxabslog,CFOT_spd_eigmin,'
                     'CFOT_spd_eigmax,CFOT_spd_cond,CFOT_tcr_penalty,'
                     'CFOT_tcr_norm,CFOT_tcr_angle,CFOT_tcr_tangent_err,'
                     'CFOT_tcr_max_angle,CFOT_cim,CFOT_cim_base_margin,'
                      'CFOT_cim_refined_margin,CFOT_cim_gain,'
                      'CFOT_cim_anchors,CFOT_imc,CFOT_imc_connect,'
                      'CFOT_imc_leak,CFOT_imc_iso,CFOT_imc_anchors,'
                     'CFOT_mlp_resnorm,CFOT_mlp_angle,BVL,BVL_pairs,'
                      'BVL_modalities,BVL_possim,BVL_negsim,CVRC,CVRC_pairs,'
                      'CVRC_modalities,CVRC_weight,CVRC_possim,CVRC_hardneg,'
                      'BVL_selected_layer,BVL_selector_utility,'
                      'BVL_selector_reliability,BVL_selector_view_gap,'
                      'BVL_selector_updates,PVSS,PVSS_pairs,PVSS_modalities,'
                      'PVSS_possim,PVSS_negsim,PVSS_resnorm,'
                      'PVSS_max_resnorm,VCQR_gate,VCQR_gate_max,VCQR_angle,'
                      'VCQR_tangent_norm,VCQR_dropout,VCP_resnorm,'
                      'VCP_max_resnorm,VCP_attention_entropy,VCP_dropout,'
                      'VCP_attention_max,VCP_effective_patches,'
                      'VCP_query_overlap,VCP_logit_std,PatchRel_loss,'
                      'PatchRel_visible,PatchRel_occluded,PatchRel_std,'
                      'PatchRel_bias,PatchRel_scale,Raw128_loss,Raw128_anchors,'
                      'Raw128_pos,Raw128_neg,Raw128_margin,Raw128_scale,'
                      'Raw128_token,Raw128_cls_distill,Raw128_cls_margin,'
                      'Raw128_teacher_conf,Raw128_reliable,PVR_loss,'
                      'PVR_view_acc,PVR_gate,PVR_gate_std,PVR_strength,'
                      'PVR_residual,PVR_layer_strength,PVR_map_disp,'
                      'PVR_scale,CIA_loss,CIA_predict,CIA_crossview,'
                      'CIA_anchors,CIA_gate,CIA_gate_std,CIA_bias,'
                      'CIA_innovation,CIA_scale,PVCA_reg,PVCA_offset_rms,'
                      'PVCA_offset_max,PVCA_bias,PVCA_strength,'
                      'PVCA_active_layers,ChannelRel_loss,ChannelRel_valid,'
                      'ChannelRel_mean,ChannelRel_std,ChannelRel_target_std,'
                      'ChannelRel_feature_change,ChannelRel_scale,'
                      'ViewOT_loss,ViewOT_acc,ViewOT_raw_cos,'
                      'ViewOT_removed,ViewOT_post_inner,ViewOT_norm,'
                      'CVET_loss,CVET_anchors,CVET_pos,CVET_hardneg,'
                      'CVET_cls_cos,CVET_norm,PVROT_loss,PVROT_pairs,'
                      'PVROT_native_cos,PVROT_trans_cos,PVROT_map_disp,'
                      'PVROT_norm_err,PVROT_angle: {}'.format(
                        epoch,
                        metrics_str,
                    )
                )

        if (
            local_rank == 0
            and bool(cfg.MODEL.TRANSITION_RESIDUAL_GATE_ENABLED)
        ):
            logger.info(
                'TRCM epoch %d: total=%.6f repair=%.6f preserve=%.6f '
                'pairs=%d modalities=%d view_cos=%.6f->%.6f '
                'update_antialign=%.6f modulation_abs=%.6f '
                'modulation_max=%.6f residual_adjust=%.6f',
                epoch,
                _meter_value(backbone_view_loss),
                _meter_value(backbone_view_stats.get('repair_loss')),
                _meter_value(backbone_view_stats.get('preserve_loss')),
                int(_meter_value(backbone_view_stats.get('prototype_pairs'))),
                int(_meter_value(backbone_view_stats.get('active_modalities'))),
                _meter_value(
                    backbone_view_stats.get('before_cross_view_similarity')
                ),
                _meter_value(
                    backbone_view_stats.get('after_cross_view_similarity')
                ),
                _meter_value(
                    backbone_view_stats.get('update_gap_antialignment')
                ),
                _meter_value(backbone_view_stats.get('modulation_abs_mean')),
                _meter_value(backbone_view_stats.get('modulation_max_abs')),
                _meter_value(
                    backbone_view_stats.get('relative_residual_adjustment')
                ),
            )

        transition_stats = None
        if hasattr(model_meta, 'finish_backbone_view_epoch'):
            transition_stats = model_meta.finish_backbone_view_epoch(epoch)
        if (
            transition_stats is not None
            and local_rank == 0
            and int(transition_stats['transition_last_finalized_epoch']) == epoch
        ):
            logger.info(
                'Transition boundary epoch %d: candidate layer=%d, gate=%s, '
                'stability=%d, macro_votes=%s, modality_votes=%s, '
                'reliability=%s, view_gap=%s, scores=%s',
                epoch,
                int(transition_stats.get(
                    'transition_candidate_layer', transition_stats['selected_layer']
                )),
                bool(transition_stats['transition_gate_passed']),
                int(transition_stats['transition_stability_count']),
                transition_stats['transition_macro_votes'],
                transition_stats['transition_modality_votes'],
                tuple(
                    round(value, 6)
                    for value in transition_stats['transition_reliability']
                ),
                tuple(
                    round(value, 6)
                    for value in transition_stats['transition_view_gap']
                ),
                tuple(
                    round(value, 6)
                    for value in transition_stats['transition_scores']
                ),
            )
            activation_epoch = int(
                transition_stats['selector_weights_frozen_at_epoch']
            )
            switch_epoch = int(
                transition_stats.get('transition_last_switch_at_epoch', 0)
            )
            if activation_epoch == epoch + 1:
                logger.info(
                    'Transition boundary activated after epoch %d: layer=%d, '
                    'BVL activation epoch=%d, dynamic=%s',
                    epoch,
                    int(transition_stats['selected_layer']),
                    activation_epoch,
                    bool(transition_stats.get('transition_dynamic_routing', False)),
                )
            elif switch_epoch == epoch + 1:
                logger.info(
                    'Dynamic transition route switched after epoch %d: '
                    'layer %d -> %d for epoch %d, total_switches=%d',
                    epoch,
                    int(transition_stats['transition_previous_layer']),
                    int(transition_stats['selected_layer']),
                    switch_epoch,
                    int(transition_stats['transition_switch_count']),
                )
            elif transition_stats['transition_selection_failed']:
                logger.info(
                    'Transition boundary selection failed by epoch %d; '
                    'BVL remains disabled',
                    epoch,
                )

        if dvnr is not None:
            dvnr_training_stats = dvnr.training_stats(torch.device(device))
            dvnr_graph_stats = dvnr.finish_epoch(epoch, torch.device(device))
            if local_rank == 0:
                logger.info(
                    'DVNR epoch %d: loss=%.4f, active_anchors=%d, '
                    'train_reliability=%.4f, seen=%d/%d (%.2f%%), groups=%d, '
                    'mutual=%.4f, temporal=%.4f, graph_reliability=%.4f, '
                    'weighted_edges=%d, cross_view_edge_fraction=%.4f',
                    epoch,
                    dvnr_training_stats['mean_loss'],
                    dvnr_training_stats['active_anchors'],
                    dvnr_training_stats['mean_reliability'],
                    dvnr_graph_stats['seen_samples'],
                    dvnr.num_samples,
                    100.0 * dvnr_graph_stats['seen_fraction'],
                    dvnr_graph_stats['active_groups'],
                    dvnr_graph_stats['mean_mutual_fraction'],
                    dvnr_graph_stats['mean_temporal_stability'],
                    dvnr_graph_stats['mean_reliability'],
                    dvnr_graph_stats['weighted_edges'],
                    dvnr_graph_stats['cross_view_weighted_edge_fraction'],
                )

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            if dist.get_rank() == 0:
                logger.info(
                    'Epoch {} done. Time per batch: {:.3f}[s] Total: {:.1f}[s]'.format(
                        epoch, time_per_batch, end_time - start_time
                    )
                )
        else:
            logger.info(
                'Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]'.format(
                    epoch, time_per_batch, train_loader.batch_size / time_per_batch
                )
            )

        if epoch % checkpoint_period == 0:
            _, rank, _ = _dist_info()
            save_standalone = (
                cfg.SOLVER.SAVE_EPOCH_WEIGHTS
                or epoch == epochs
            )
            if rank == 0 and save_standalone:
                model_meta = model.module if hasattr(model, 'module') else model
                _atomic_torch_save(
                    model_meta.state_dict(),
                    os.path.join(
                        cfg.OUTPUT_DIR,
                        cfg.MODEL.NAME + '_{}.pth'.format(epoch),
                    ),
                )
            _save_training_checkpoint(
                cfg,
                epoch,
                model,
                center_criterion,
                optimizer,
                optimizer_center,
                scheduler,
                scaler,
                proto_bank,
                dvnr=dvnr,
                backbone_view_consensus=backbone_view_consensus,
            )

        if _should_run_validation(cfg, epoch):
            _run_validation(
                cfg,
                model,
                evaluator,
                val_loaders,
                num_querys,
                logger,
                epoch,
            )
        if cfg.SOLVER.STOP_AFTER_EPOCH and epoch >= cfg.SOLVER.STOP_AFTER_EPOCH:
            logger.info('Reached resumable prefix stop at Epoch %d; scheduler horizon remains %d', epoch, epochs)
            break


def do_inference(cfg,
                 model,
                 val_loaders,
                 num_querys):
    device = 'cuda'
    logger = logging.getLogger('transreid.test')
    logger.info('Enter inferencing')

    evaluator = R1_mAP_eval(
        max_rank=50,
        feat_norm=cfg.TEST.FEAT_NORM,
        reranking=cfg.TEST.RE_RANKING,
        top_k=cfg.TEST.TOP_K_EVAL,
        logger=logger,
    )

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []
    for mode, (val_loader, num_query) in enumerate(zip(val_loaders, num_querys), start=1):
        evaluator.set_query_num(mode, num_query)

        for img, vid, camid, camidt, modid, imgpath in val_loader:
            with torch.no_grad():
                img = img.to(device)

                feat = model(
                    img,
                    camids=camidt.to(device),
                    mode=mode,
                )
                evaluator.update((feat, vid, camid, modid), mode)
                img_path_list.extend(imgpath)

    evaluator.split_all()
    cmc, mAP, *_ = evaluator.compute()

    logger.info('Validation Results ')
    logger.info('mAP: {:.2%}'.format(mAP))
    for r in [1, 5, 10]:
        logger.info('CMC curve, Rank-{:<3}:{:.2%}'.format(r, cmc[r - 1]))
    return cmc[0], cmc[4]
