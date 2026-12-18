"""Fresh training-only reference sets, independent of the main PKM sampler."""
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image


class IdentityEvidenceSampler:
    def __init__(self, cfg, train_dataset, rank=0, world_size=1):
        self.cfg, self.rank, self.world_size = cfg, rank, world_size
        manifest = json.loads(Path(cfg.EVIDENCE.SPLIT_MANIFEST).read_text())
        self.audit_ids = set(manifest['audit_ids'])
        self.design_ids = set(manifest['design_ids'])
        self.groups = defaultdict(list)
        for modality, name in enumerate(train_dataset.modalities):
            for path, pid, camera, _ in train_dataset.dataset[name]:
                self.groups[(int(pid), modality, int(camera))].append(path)
        self.eligible = defaultdict(list)
        for pid in sorted(self.design_ids | self.audit_ids):
            for m in range(3):
                for v in (0, 1):
                    own = [c for c in range(7) if int(c >= 5) == v and len(self.groups[(pid,m,c)]) >= 9]
                    opposite = [c for c in range(7) if int(c >= 5) != v and len(self.groups[(pid,m,c)]) >= 8]
                    if own and opposite:
                        self.eligible[(m,v)].append(pid)
        self.transform = T.Compose([T.Resize(cfg.INPUT.SIZE_TEST), T.ToTensor(),
                                   T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD)])
        if any(not self.eligible[(m,v)] for m in range(3) for v in (0,1)):
            raise RuntimeError('no eligible evidence anchors in a modality/view cell')
        self.trace = Path(cfg.OUTPUT_DIR) / f'evidence_rank{rank}.jsonl'
        self.coverage = {str(k): len(v) for k,v in self.eligible.items()}

    def make(self, epoch, iteration):
        if iteration % self.cfg.EVIDENCE.INTERVAL:
            return None
        slot = iteration // self.cfg.EVIDENCE.INTERVAL * self.world_size + self.rank
        m, view = slot % 3, (slot // 3) % 2
        rng = random.Random(self.cfg.SOLVER.SEED + epoch * 1000003 + slot)
        candidates = self.eligible[(m,view)]
        pid = rng.choice(candidates)
        allowed_ids = self.audit_ids if pid in self.audit_ids else self.design_ids
        anchor_camera = rng.choice([c for c in range(7) if int(c>=5)==view and len(self.groups[(pid,m,c)])>=9])
        anchor = rng.choice(self.groups[(pid,m,anchor_camera)])
        paths, cameras, relation_cameras = [anchor], [anchor_camera], []
        for reference_view in (view, 1-view):
            possible = [c for c in range(7) if int(c>=5)==reference_view
                        and len([p for p in self.groups[(pid,m,c)] if p!=anchor])>=8]
            different = [c for c in possible if c!=anchor_camera]
            camera = rng.choice(different or possible)
            positive_paths = rng.sample([p for p in self.groups[(pid,m,camera)] if p!=anchor],8)
            paths.extend(positive_paths)
            cameras.extend([camera]*8)
            relation_cameras.append(camera)
        negative_ids = []
        for camera in relation_cameras:
            candidates = [other for other in sorted(allowed_ids) if other!=pid and self.groups[(other,m,camera)]]
            count = min(len(candidates), self.cfg.EVIDENCE.NEGATIVE_CANDIDATES)
            if count < 8:
                raise RuntimeError('fewer than eight camera-matched negative identities')
            chosen = rng.sample(candidates,count)
            negative_ids.append(chosen)
            paths.extend(rng.choice(self.groups[(other,m,camera)]) for other in chosen)
            cameras.extend([camera]*count)
        images=[]
        for path in paths:
            with Image.open(path) as image:
                images.append(self.transform(image.convert('RGB')))
        # Spatial/noise choices use an isolated generator, never main-training RNG.
        return {'images': torch.stack(images), 'cameras': torch.tensor(cameras),
                'modality': m, 'pid': pid, 'view': view,
                'audit': pid in self.audit_ids, 'epoch': epoch, 'iteration': iteration,
                'rank': self.rank, 'negative_counts': [len(v) for v in negative_ids],
                'negative_ids': negative_ids, 'random_region': rng.randrange(16),
                'noise_seed': self.cfg.SOLVER.SEED+epoch*1000003+slot,
                'mode': self.cfg.EVIDENCE.MODE, 'margin': self.cfg.EVIDENCE.MARGIN,
                'same_camera_differs': relation_cameras[0] != anchor_camera,
                'supervise': self.cfg.EVIDENCE.MODE != 'observe' and pid not in self.audit_ids}

    def record(self, stats):
        with self.trace.open('a') as stream:
            stream.write(json.dumps(stats)+'\n')
