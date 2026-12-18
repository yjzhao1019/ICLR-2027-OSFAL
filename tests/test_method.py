import unittest
import numpy as np
import torch
import torch.nn.functional as F

from model.cfot import CFOTModule
from loss.cross_view_prototype_loss import CrossViewPrototypeLoss
from utils.metrics import eval_func


class MethodTests(unittest.TestCase):
    def test_cayley_isometry_inverse_and_gradient(self):
        torch.manual_seed(1)
        module = CFOTModule(8,2,use_view=False,orthogonal_param='cayley',
                            transport_weight=0.0,commutator_weight=0.0)
        raw = torch.randn(8,8,requires_grad=True)
        matrix = module._cayley_matrix(raw)
        torch.testing.assert_close(matrix.T @ matrix,torch.eye(8),atol=2e-6,rtol=2e-6)
        inverse = module._cayley_matrix(raw,inverse=True)
        torch.testing.assert_close(inverse @ matrix,torch.eye(8),atol=2e-6,rtol=2e-6)
        points = torch.randn(4,8)
        mapped = points @ matrix.T
        torch.testing.assert_close(torch.cdist(mapped,mapped),torch.cdist(points,points),atol=2e-6,rtol=2e-6)
        mapped[0,0].backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(float(raw.grad.norm()),0)

    def test_llcvl_separates_modalities_and_uses_identity_diagonal(self):
        torch.manual_seed(2)
        features = torch.randn(12,8,requires_grad=True)
        labels = torch.tensor([0,0,1,1]*3)
        modalities = torch.tensor([0]*4+[1]*4+[2]*4)
        views = torch.tensor([0,1,0,1]*3)
        criterion = CrossViewPrototypeLoss(.2)
        observed = criterion(features,labels,modalities,views)
        expected = []
        for mode in (0,1,2):
            f = F.normalize(features[modalities==mode],dim=1)
            scores = f[[0,2]] @ f[[1,3]].T / .2
            target = torch.arange(2)
            expected.append((F.cross_entropy(scores,target)+F.cross_entropy(scores.T,target))/2)
        torch.testing.assert_close(observed,torch.stack(expected).mean())
        observed.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        # Only one valid ID per modality: no cross-ID contrastive classes.
        self.assertEqual(float(criterion(features[:2],labels[:2],modalities[:2],views[:2])),0)

    def test_metric_excludes_different_id_same_camera(self):
        # An incorrect same-camera candidate must be removed too.
        order = np.array([[0,1,2]])
        cmc,map_value = eval_func(order,np.array([7]),np.array([99,7,8]),
                                  np.array([0]),np.array([0,1,2]),max_rank=2)
        self.assertEqual(float(cmc[0]),1)
        self.assertEqual(float(map_value),1)


if __name__ == '__main__':
    unittest.main()
