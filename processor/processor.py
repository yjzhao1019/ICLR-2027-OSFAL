"""OSFAL training and evaluation with the UAD baseline objectives."""

import csv
import json
import logging
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.cuda import amp
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval


def _dist_info():
    dist_on = (
        dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1)
    )
    rank = dist.get_rank() if dist_on else 0
    world_size = dist.get_world_size() if dist_on else 1
    return (dist_on, rank, world_size)


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def _atomic_torch_save(payload, path):
    tmp_path = "{}.tmp.{}".format(path, os.getpid())
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_save(payload, path):
    tmp_path = "{}.tmp.{}".format(path, os.getpid())
    with open(tmp_path, "w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp_path, path)


def _should_run_validation(cfg, epoch):
    dense_after = int(cfg.SOLVER.EVAL_DENSE_AFTER_EPOCH)
    if dense_after >= 0 and epoch > dense_after:
        return True
    return epoch % int(cfg.SOLVER.EVAL_PERIOD) == 0


def _save_best_model_weights(cfg, epoch, model, mAP, cmc, logger):
    if not cfg.SOLVER.SAVE_BEST_WEIGHTS:
        return
    state_path = os.path.join(cfg.OUTPUT_DIR, "best_metrics.json")
    if os.path.isfile(state_path):
        with open(state_path, "r") as stream:
            best_state = json.load(stream)
    else:
        best_state = {}
    model_meta = model.module if hasattr(model, "module") else model
    model_state = None
    updated = False
    candidates = (
        ("mAP", float(mAP), float(cmc[0])),
        ("rank1", float(cmc[0]), float(mAP)),
    )
    for metric_name, score, tie_break in candidates:
        record = best_state.get(metric_name)
        weight_path = os.path.join(
            cfg.OUTPUT_DIR, "{}_best_{}.pth".format(cfg.MODEL.NAME, metric_name)
        )
        is_better = (
            record is None
            or score > float(record["score"])
            or (
                score == float(record["score"])
                and tie_break > float(record["tie_break"])
            )
            or (not os.path.isfile(weight_path))
        )
        if not is_better:
            continue
        if model_state is None:
            model_state = model_meta.state_dict()
        _atomic_torch_save(model_state, weight_path)
        best_state[metric_name] = {
            "epoch": int(epoch),
            "score": score,
            "tie_break": tie_break,
            "mAP": float(mAP),
            "rank1": float(cmc[0]),
            "rank5": float(cmc[4]),
            "rank10": float(cmc[9]),
            "weight": os.path.basename(weight_path),
        }
        logger.info(
            "Saved new best-%s model at epoch %d: mAP %.2f%%, Rank-1 %.2f%%",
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
):
    (dist_on, rank, world_size) = _dist_info()
    local_rng = _capture_rng_state()
    if dist_on:
        rng_states = [None] * world_size
        dist.all_gather_object(rng_states, local_rng)
    else:
        rng_states = [local_rng]
    if rank != 0:
        return
    model_meta = model.module if hasattr(model, "module") else model
    payload = {
        "format_version": 1,
        "epoch": epoch,
        "model": model_meta.state_dict(),
        "center_criterion": center_criterion.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_center": optimizer_center.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "prototype_bank": proto_bank.state_dict() if proto_bank is not None else None,
        "rng_states": rng_states,
        "config": str(cfg),
    }
    _atomic_torch_save(payload, os.path.join(cfg.OUTPUT_DIR, "checkpoint_last.pth"))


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
):
    checkpoint = torch.load(path, map_location="cpu")
    model_meta = model.module if hasattr(model, "module") else model
    model_meta.load_state_dict(checkpoint["model"])
    center_criterion.load_state_dict(checkpoint["center_criterion"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    optimizer_center.load_state_dict(checkpoint["optimizer_center"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    if proto_bank is not None and checkpoint.get("prototype_bank") is not None:
        proto_bank.load_state_dict(checkpoint["prototype_bank"])
    (_, rank, _) = _dist_info()
    rng_states = checkpoint.get("rng_states") or []
    if rng_states:
        _restore_rng_state(rng_states[min(rank, len(rng_states) - 1)])
    if rank == 0:
        logger.info(
            "Resumed full training state from %s at epoch %d", path, checkpoint["epoch"]
        )
    return int(checkpoint["epoch"])


def _evaluation_state_path(output_dir):
    return os.path.join(output_dir, "evaluation_completed_epoch.txt")


def _read_completed_evaluation(output_dir):
    path = _evaluation_state_path(output_dir)
    if not os.path.isfile(path):
        return 0
    with open(path, "r") as stream:
        value = stream.read().strip()
    return int(value) if value else 0


def _mark_evaluation_complete(output_dir, epoch):
    path = _evaluation_state_path(output_dir)
    tmp_path = "{}.tmp.{}".format(path, os.getpid())
    with open(tmp_path, "w") as stream:
        stream.write("{}\n".format(epoch))
    os.replace(tmp_path, path)


def _record_metrics(output_dir, epoch, mAP, cmc):
    path = os.path.join(output_dir, "metrics_per_epoch.csv")
    rows = {}
    if os.path.isfile(path):
        with open(path, "r", newline="") as stream:
            for row in csv.DictReader(stream):
                rows[int(row["epoch"])] = row
    rows[epoch] = {
        "epoch": epoch,
        "mAP": "{:.8f}".format(float(mAP)),
        "rank1": "{:.8f}".format(float(cmc[0])),
        "rank5": "{:.8f}".format(float(cmc[4])),
        "rank10": "{:.8f}".format(float(cmc[9])),
    }
    tmp_path = "{}.tmp.{}".format(path, os.getpid())
    with open(tmp_path, "w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["epoch", "mAP", "rank1", "rank5", "rank10"]
        )
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
    os.replace(tmp_path, path)


def _run_validation(cfg, model, evaluator, val_loaders, num_querys, logger, epoch):
    evaluator.reset()
    eval_model = model.module if hasattr(model, "module") else model
    eval_model.eval()
    (dist_on, rank, world_size) = _dist_info()
    for mode, (val_loader, num_query) in enumerate(
        zip(val_loaders, num_querys), start=1
    ):
        evaluator.set_query_num(mode, num_query)
        if dist_on and (mode - 1) % world_size != rank:
            continue
        for img, vid, camid, camidt, modid, _ in val_loader:
            with torch.no_grad():
                img = img.to("cuda")
                feat = eval_model(img, camids=camidt.to("cuda"), mode=mode)
                evaluator.update((feat, vid, camid, modid), mode)
    evaluator.split_all()
    (cmc, mAP, spectral_results, *_) = evaluator.compute()
    if cmc is not None:
        if cfg.TEST.EVAL_VIEW_PAIRS:
            protocols = {
                "epoch": epoch,
                "units": "fractions",
                "merged": dict(
                    mAP=float(mAP),
                    rank1=float(cmc[0]),
                    rank5=float(cmc[4]),
                    rank10=float(cmc[9]),
                ),
                "views": evaluator.last_view_results,
                "spectral": {
                    "{}_to_{}".format(int(q), int(g)): dict(
                        mAP=float(ap),
                        rank1=float(c[0]),
                        rank5=float(c[4]),
                        rank10=float(c[9]),
                    )
                    for (q, g, c, ap) in spectral_results
                },
            }
            with open(
                os.path.join(cfg.OUTPUT_DIR, "protocols_epoch{}.json".format(epoch)),
                "w",
            ) as handle:
                json.dump(protocols, handle, indent=2)
        logger.info("Validation Results - Epoch: %d", epoch)
        logger.info("mAP: %.2f%%", mAP * 100)
        for r in (1, 5, 10):
            logger.info("CMC curve, Rank-%-2d: %.2f%%", r, cmc[r - 1] * 100)
        _record_metrics(cfg.OUTPUT_DIR, epoch, mAP, cmc)
        _save_best_model_weights(cfg, epoch, model, mAP, cmc, logger)
        _mark_evaluation_complete(cfg.OUTPUT_DIR, epoch)
    torch.cuda.empty_cache()
    if dist_on:
        dist.barrier()
    return (cmc, mAP)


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
    loss = (
        sum(((center - g_cent).pow(2).sum(1) for center in centers)).mean()
        / num_modalities
    )
    ids = target.reshape(-1, group_size)[:, 0].long()
    return (loss, ids, g_cent)


class PrototypeBank(nn.Module):

    def __init__(self, num_classes, feat_dim, momentum=0.2, device="cuda"):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.m = momentum
        self.register_buffer(
            "prototypes", torch.zeros(num_classes, feat_dim, device=device)
        )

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
            (ids_all, gc_all) = (ids_local, gcent_local)
        (C, _) = self.prototypes.shape
        proto_sum = torch.zeros_like(self.prototypes)
        proto_count = torch.zeros(C, device=self.prototypes.device)
        proto_sum.index_add_(0, ids_all, gc_all)
        proto_count.index_add_(
            0, ids_all, torch.ones_like(ids_all, dtype=proto_count.dtype)
        )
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
        need = norms[ids] < 1e-06
        if need.any():
            P[ids[need]] = g_cent[need]
        P = F.normalize(P, dim=1)
    logits = f @ P.t() / tau
    loss = F.cross_entropy(logits, target_rep)
    return loss


def do_inference(cfg, model, val_loaders, num_querys):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")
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
            print("Using {} GPUs for inference".format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)
    model.eval()
    img_path_list = []
    for mode, (val_loader, num_query) in enumerate(
        zip(val_loaders, num_querys), start=1
    ):
        evaluator.set_query_num(mode, num_query)
        for img, vid, camid, camidt, modid, imgpath in val_loader:
            with torch.no_grad():
                img = img.to(device)
                feat = model(img, camids=camidt.to(device), mode=mode)
                evaluator.update((feat, vid, camid, modid), mode)
                img_path_list.extend(imgpath)
    evaluator.split_all()
    (cmc, mAP, *_) = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.2%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.2%}".format(r, cmc[r - 1]))
    return (cmc[0], cmc[4])


def _loss_scale(epoch, warmup, rampup):
    if epoch <= warmup:
        return 0.0
    return min(1.0, float(epoch - warmup) / rampup) if rampup > 0 else 1.0


def do_train(
    cfg,
    model,
    center_criterion,
    train_loader,
    val_loaders,
    optimizer,
    optimizer_center,
    scheduler,
    loss_fn,
    num_querys,
    local_rank,
):
    logger = logging.getLogger("transreid.train")
    model.to(local_rank)
    if cfg.MODEL.DIST_TRAIN and torch.cuda.device_count() > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True
        )
        torch.set_num_threads(16 if local_rank == 0 else 4)
    model_meta = model.module if hasattr(model, "module") else model
    evaluator = R1_mAP_eval(
        max_rank=50,
        feat_norm=cfg.TEST.FEAT_NORM,
        reranking=cfg.TEST.RE_RANKING,
        top_k=cfg.TEST.TOP_K_EVAL,
        logger=logger,
    )
    evaluator.evaluate_view_pairs = cfg.TEST.EVAL_VIEW_PAIRS
    scaler = amp.GradScaler()
    loss_type = cfg.SOLVER.LOSS_TYPE.lower().strip()
    use_aux = loss_type != "base"
    proto_bank = (
        PrototypeBank(
            model_meta.num_classes,
            model_meta.in_planes,
            momentum=cfg.MODEL.GPD_MOMENTUM,
            device="cuda",
        )
        if use_aux
        else None
    )
    resume_path = cfg.SOLVER.RESUME_PATH.strip()
    if not resume_path and cfg.SOLVER.AUTO_RESUME:
        candidate = os.path.join(cfg.OUTPUT_DIR, "checkpoint_last.pth")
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
        )
    if completed_epoch and _should_run_validation(cfg, completed_epoch):
        if _read_completed_evaluation(cfg.OUTPUT_DIR) < completed_epoch:
            _run_validation(
                cfg, model, evaluator, val_loaders, num_querys, logger, completed_epoch
            )
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for epoch in range(completed_epoch + 1, cfg.SOLVER.MAX_EPOCHS + 1):
        start = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()
        model_meta.start_backbone_view_epoch(epoch)
        ocsfa_scale = _loss_scale(
            epoch, cfg.MODEL.CFOT_WARMUP_EPOCHS, cfg.MODEL.CFOT_RAMPUP_EPOCHS
        )
        llcvl_scale = 0.0
        if model_meta.use_backbone_view_loss:
            stats = model_meta.adaptive_view_layer_selector.stats()
            activation = int(stats.get("selector_weights_frozen_at_epoch", 0))
            if stats.get("selector_weights_frozen") and epoch >= activation:
                ramp = cfg.MODEL.BACKBONE_VIEW_LOSS_RAMPUP_EPOCHS
                llcvl_scale = (
                    min(1.0, float(epoch - activation + 1) / ramp) if ramp > 0 else 1.0
                )
        optimizer.zero_grad()
        optimizer_center.zero_grad()
        for iteration, batch in enumerate(train_loader, start=1):
            images, ids, cameras = batch[:3]
            images = [image.to("cuda") for image in images]
            cameras = [camera.to("cuda") for camera in cameras]
            ids = ids.to("cuda")
            modalities = len(images)
            targets = ids.repeat(modalities)
            with amp.autocast(enabled=True):
                scores, features, neck, ocsfa_loss, llcvl_loss = model(
                    images, ids, cameras
                )
                loss, identity_loss, triplet_loss = loss_fn(scores, features, targets)
                if ocsfa_loss is not None:
                    loss = loss + cfg.MODEL.CFOT_LOSS_WEIGHT * ocsfa_scale * ocsfa_loss
                if llcvl_loss is not None:
                    loss = (
                        loss
                        + cfg.MODEL.BACKBONE_VIEW_LOSS_WEIGHT * llcvl_scale * llcvl_loss
                    )
                if use_aux:
                    pca_loss, prototype_ids, centers = PCA(
                        features,
                        ids,
                        num_modalities=modalities,
                        group_size=cfg.DATALOADER.NUM_INSTANCE,
                    )
                    gpd_loss = GPD(
                        features,
                        ids,
                        proto_bank,
                        prototype_ids,
                        centers,
                        num_modalities=modalities,
                        tau=0.03,
                    )
                    if "pca" in loss_type:
                        loss += pca_loss * cfg.MODEL.PCA_LOSS_WEIGHT
                    if "gpd" in loss_type:
                        loss += gpd_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            if use_aux:
                with torch.no_grad():
                    proto_bank.update(prototype_ids, centers, ddp=cfg.MODEL.DIST_TRAIN)
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            accuracy = scores.max(1)[1].eq(targets).float().mean()
            loss_meter.update(loss.item(), ids.size(0))
            acc_meter.update(accuracy, 1)
            torch.cuda.synchronize()
            if iteration % cfg.SOLVER.LOG_PERIOD == 0 and local_rank == 0:
                logger.info(
                    "Epoch %d [%d/%d] loss %.4f accuracy %.4f LR %.2e",
                    epoch,
                    iteration,
                    len(train_loader),
                    loss_meter.avg,
                    acc_meter.avg,
                    scheduler._get_lr(epoch)[0],
                )
        transition = model_meta.finish_backbone_view_epoch(epoch)
        if transition is not None and local_rank == 0:
            logger.info("LLCVL localization: %s", transition)
        if local_rank == 0:
            logger.info(
                "Epoch %d completed in %.1f seconds", epoch, time.time() - start
            )
        if epoch % cfg.SOLVER.CHECKPOINT_PERIOD == 0:
            if local_rank == 0 and (
                cfg.SOLVER.SAVE_EPOCH_WEIGHTS or epoch == cfg.SOLVER.MAX_EPOCHS
            ):
                _atomic_torch_save(
                    model_meta.state_dict(),
                    os.path.join(cfg.OUTPUT_DIR, f"{cfg.MODEL.NAME}_{epoch}.pth"),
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
            )
        if _should_run_validation(cfg, epoch):
            _run_validation(
                cfg, model, evaluator, val_loaders, num_querys, logger, epoch
            )
