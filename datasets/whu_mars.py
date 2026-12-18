# encoding: utf-8

import glob
import json
import re

import os.path as osp

from .bases import BaseImageDataset


class WHU_MARS(BaseImageDataset):
    """
    WHU-MARS
    Reference:
    Zhao et al. WHU-MARS: A Multispectral Aerial-Ground Benchmark Towards Any-Scenario Person Re-Identification. CVPR 2026.
    URL: https://github.com/msm8976/WHU-MARS

    Dataset statistics:
    # identities: 1,000/2,337
    # images: 185,922/434,620
    """
    dataset_dir = 'WHU-MARS'
    # dataset_dir = 'WHU-MARS_2337'

    def __init__(
        self,
        root='',
        verbose=True,
        pid_begin=0,
        modalities=None,
        dataset_dir='',
        internal_protocol_path='',
        **kwargs
    ):
        super(WHU_MARS, self).__init__()
        if modalities is None:
            raise ValueError("DATASETS.MODALITIES are not be set.")
        self.modality_ls = list(modalities)
        dataset_name = str(dataset_dir).strip() or self.dataset_dir
        self.dataset_dir = osp.join(root, dataset_name)
        self.train_dir = osp.join(self.dataset_dir, 'train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'test')

        self._check_before_run()
        self.pid_begin = pid_begin
        protocol = self._load_internal_protocol(internal_protocol_path)
        if protocol is None:
            train = self._process_dir(self.train_dir, relabel=True)
            query = self._process_dir(self.query_dir, relabel=False)
            gallery = self._process_dir(self.gallery_dir, relabel=False)
        else:
            train_original_pids = set(protocol['train_original_pids'])
            train = self._process_dir(
                self.train_dir,
                relabel=True,
                allowed_pids=train_original_pids,
            )
            query = self._records_from_protocol(
                protocol['internal_protocol']['query_records']
            )
            gallery = self._records_from_protocol(
                protocol['internal_protocol']['gallery_records']
            )

        if verbose:
            print("=> WHU-MARS loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _load_internal_protocol(self, protocol_path):
        protocol_path = str(protocol_path).strip()
        if not protocol_path:
            return None
        with open(protocol_path, 'r', encoding='utf-8') as handle:
            protocol = json.load(handle)
        if protocol.get('dataset') != 'WHU-MARS':
            raise ValueError('internal protocol dataset must be WHU-MARS')
        if not protocol.get('validation', {}).get('passed', False):
            raise ValueError('internal protocol has not passed validation')
        return protocol

    def _records_from_protocol(self, records):
        dataset = {modality: [] for modality in self.modality_ls}
        for record in records:
            modality_id = int(record['modality'])
            if not 1 <= modality_id <= len(self.modality_ls):
                raise ValueError(
                    'invalid protocol modality {}'.format(modality_id)
                )
            modality_name = self.modality_ls[modality_id - 1]
            image_path = osp.join(
                self.dataset_dir,
                *str(record['path']).split('/'),
            )
            dataset[modality_name].append((
                image_path,
                int(record['pid']),
                int(record['camera']),
                modality_id,
            ))
        return dataset

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False, allowed_pids=None):
        dataset = dict()
        pid_container = set()
        pattern = re.compile(r'(\d+)_c(\d+)')

        for modality_name in self.modality_ls:
            modality_dir = osp.join(dir_path, modality_name)
            img_paths = glob.glob(osp.join(modality_dir, '*.jpg'))
            img_paths = sorted(img_paths)
            for img_path in img_paths:
                basename = osp.basename(img_path)
                pid, _ = map(int, pattern.search(basename).groups())
                if allowed_pids is not None and pid not in allowed_pids:
                    continue
                pid_container.add(pid)

        if allowed_pids is not None and pid_container != set(allowed_pids):
            missing = sorted(set(allowed_pids) - pid_container)
            raise ValueError(
                'internal protocol train PIDs missing from dataset: {}'.format(
                    missing[:10]
                )
            )

        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}

        for mindex, modality_name in enumerate(self.modality_ls, 1):
            modality_dir = osp.join(dir_path, modality_name)
            img_paths = glob.glob(osp.join(modality_dir, '*.jpg'))
            img_paths = sorted(img_paths)

            for img_path in img_paths:
                basename = osp.basename(img_path)
                pid, camid = map(int, pattern.search(basename).groups())
                if allowed_pids is not None and pid not in allowed_pids:
                    continue
                # for WHU-MARS-1000-GD
                # if pid<1000 or pid>=2000 or camid>5:
                #     continue
                camid -= 1
                if relabel:
                    pid = pid2label[pid]
                dataset.setdefault(modality_name, []).append((img_path, pid, camid, mindex))
        return dataset
