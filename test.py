import os
from config import cfg
import argparse
from datasets import make_dataloader
from model import make_model
from processor import do_inference
from utils.logger import setup_logger
from utils.checkpoint import load_checkpoint


def setup_cuda_visible_devices(cfg):
    env_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    alias_devices = os.environ.get('CUDA_VISIBLE_DEVICE')
    if env_devices:
        return
    if alias_devices:
        os.environ['CUDA_VISIBLE_DEVICES'] = alias_devices
    elif cfg.MODEL.DEVICE_ID:
        os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)

    args = parser.parse_args()


    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    # Evaluation uses the complete released model, not ImageNet initialization.
    # The train loader is constructed by the shared data factory on one device.
    cfg.MODEL.PRETRAIN_CHOICE = 'none'
    cfg.MODEL.DIST_TRAIN = False
    cfg.MODEL.CFOT_CENTER_ALIGN_UPDATE_IN_EVAL = False
    cfg.freeze()

    setup_cuda_visible_devices(cfg)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)

    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num = view_num)
    load_checkpoint(model, cfg.TEST.WEIGHT)

    do_inference(cfg,
                 model,
                 val_loader,
                 num_query)
