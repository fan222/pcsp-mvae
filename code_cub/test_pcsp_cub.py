"""Fast architecture/objective smoke test for PCSP CUB."""
import argparse
import unittest

import torch
from fixed_test_protocol import validate_fixed_manifest

from models import PCSP_CUB
from objectives import m_pcsp_elbo


class PCSPCUBSmokeTest(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(
            latent_dim_w=8, latent_dim_z=12, latent_dim_u=20,
            prototypes_z=4, warmup_epochs=2, transition_epochs=2,
            prototype_batches=2, beta=2.5, llik_scaling_sent=5.0,
            datadir='../../data_cub', device='cpu')
        self.model = PCSP_CUB(self.args, torch.device('cpu'))

    def _inputs(self, batch=4):
        image = torch.rand(batch, 3, 64, 64)
        token = torch.nn.functional.one_hot(torch.randint(0, 1590, (batch, 32)), 1590).float()
        return [image, token]

    def test_shared_feature_dimension_and_forward_objective(self):
        data = self._inputs()
        value = m_pcsp_elbo(self.model, data, epoch=1)
        self.assertTrue(torch.isfinite(value))
        self.assertEqual([x.shape[-1] for x in self.model._last_shared_features], [1024, 1024])
        (-value).backward()
        self.assertIsNotNone(self.model.fc_mu_z.weight.grad)
        self.assertIsNotNone(self.model.fc_lv_z.weight.grad)

    def test_prototype_prior_schedule_assignment_and_update(self):
        self.model.initialize_prototypes(torch.randn(12, 1024))
        self.assertTrue(bool(self.model.prototype_initialized))
        self.assertEqual(self.model.prototype_weight(2), 0.0)
        self.assertEqual(self.model.prototype_weight(3), 0.5)
        self.assertEqual(self.model.prototype_weight(4), 1.0)
        before = self.model.means_z.detach().clone()
        self.model.accumulate_out_zs([torch.randn(4, 1024), torch.randn(4, 1024)])
        self.assertEqual(self.model.out_zs_accumulator[0].shape, (4, 1024))
        self.model.epoch_end_update_prototypes(momentum=0.5)
        self.assertEqual(self.model.means_z.shape, before.shape)

    def test_unconditional_generations_have_expected_shapes(self):
        self.model.initialize_prototypes(torch.randn(12, 1024))
        images, text = self.model.generate_unconditional(3, coherence_calculation=True)
        self.assertEqual(tuple(images.shape), (3, 3, 64, 64))
        self.assertEqual(tuple(text.shape), (3, 32, 1590))

    def test_canonical_fixed_pairs_manifest(self):
        path = '../../data_cub/cub_test_fixed_pairs.csv'
        self.assertEqual(len(validate_fixed_manifest(path)), 64)

    def test_cub_dataset_alignment_and_shapes(self):
        train, test = self.model.getDataLoaders(2, device='cpu')
        batch = next(iter(train))
        image = batch[0][0]
        caption = batch[1][0]
        self.assertEqual(tuple(image.shape), (2, 3, 64, 64))
        self.assertEqual(tuple(caption.shape), (2, 32, 1590))
        self.assertEqual(len(test.dataset), 29330)
        self.assertEqual(len(self.model.test_sentences), 29330)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_forward_backward(self):
        device = torch.device('cuda:0')
        model = self.model.to(device)
        data = [value.to(device) for value in self._inputs(batch=2)]
        loss = -m_pcsp_elbo(model, data, epoch=1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.fc_mu_z.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
