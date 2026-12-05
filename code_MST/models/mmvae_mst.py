# MNIST-SVHN-Text multi-modal model specification
import os
import json
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from numpy import sqrt, prod
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from torchvision import transforms
import numpy as np
import random
from PIL import Image
from .mmvae import MMVAE
from .vae_mst import MNISTVAE, SVHNVAE, TextVAE
from utils import Constants
import math

# Only image modalities (MNIST=0, SVHN=1) need FID; Text=2 is not an image
FID_MODALITIES = [0, 1]


class MST_3modalities(MMVAE):
    def __init__(self, params, device):
        super(MST_3modalities, self).__init__(
            device, dist.Laplace, params, params.input_size,
            MNISTVAE, SVHNVAE, TextVAE)

        self._pu_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False)
        ])
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_z), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_z), requires_grad=False)
        ])
        self.modelName = 'mst-3modalities'

        # Fix model names for individual models
        modality_names = ['mst_mnist', 'mst_svhn', 'mst_text']
        for idx, vae in enumerate(self.vaes):
            vae.modelName = modality_names[idx]

        # Set likelihood scaling based on SVHN reference data size
        ref_d_size = 3 * 32 * 32  # SVHN data size
        d_sizes = [1 * 28 * 28,  # MNIST
                   3 * 32 * 32,  # SVHN
                   params.len_sequence]  # Text
        for idx, vae in enumerate(self.vaes):
            vae.llik_scaling = float(ref_d_size / d_sizes[idx])

        self.tmpdir = params.tmpdir
        self.number_components = params.number_components
        self.assignments_history = nn.Parameter(torch.zeros(self.number_components), requires_grad=False)
        self.input_size = params.input_size
        self.device = device
        self.means_z = nn.Parameter(
            torch.zeros(int(self.number_components), int(self.input_size)), requires_grad=False)
        self.out_zs_accumulator = []

        # Load alphabet for text processing
        self.len_sequence = params.len_sequence
        self.alphabet = params.alphabet

    @property
    def pu_params(self):
        return self._pu_params[0], F.softmax(self._pu_params[1], dim=1) * self._pu_params[1].size(-1)

    @property
    def pz_params(self):
        return self._pz_params[0], F.softmax(self._pz_params[1], dim=1) * self._pz_params[1].size(-1)

    def log_prob_sz(self, Xz_nn, zs):
        Xz_nn = Xz_nn.detach()
        qz_x_mean, qz_x_lv = self.generate_pzx_params(Xz_nn)
        q_z = self.pz(qz_x_mean.unsqueeze(0), qz_x_lv.unsqueeze(0))
        return q_z.log_prob(zs).sum(-1)

    def get_pseudo_outz(self):
        return self.means_z

    def generate_pzx_params(self, out_z):
        lv_z = self.fc_lv_z(out_z)
        return self.fc_mu_z(out_z), F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta

    def getDataLoaders(self, batch_size, shuffle=True, device='cuda'):
        transform_mnist = transforms.Compose([
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(size=(28, 28), interpolation=Image.BICUBIC),
            transforms.ToTensor()
        ])
        transform_svhn = transforms.Compose([transforms.ToTensor()])
        transforms_list = [transform_mnist, transform_svhn]

        from datasets_MST import SVHNMNIST
        train = SVHNMNIST(self.tmpdir, self.len_sequence, self.alphabet,
                          train=True, transform=transforms_list,
                          data_multiplications=self.params.data_multiplications,
                          pairing_seed=self.params.pairing_seed)
        test = SVHNMNIST(self.tmpdir, self.len_sequence, self.alphabet,
                         train=False, transform=transforms_list,
                         data_multiplications=self.params.data_multiplications,
                         pairing_seed=self.params.pairing_seed + 1)
        kwargs = {} if device == 'cpu' else {'num_workers': 2, 'pin_memory': True}
        if os.name == 'nt':
            kwargs['num_workers'] = 0

        def seed_worker(worker_id):
            worker_seed = self.params.seed + worker_id
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)

        train_generator = torch.Generator()
        train_generator.manual_seed(self.params.seed)
        test_generator = torch.Generator()
        test_generator.manual_seed(self.params.seed + 1)

        train_loader = DataLoader(train, batch_size=batch_size, shuffle=shuffle,
                                  worker_init_fn=seed_worker, generator=train_generator,
                                  **kwargs)
        test_loader = DataLoader(test, batch_size=batch_size, shuffle=False,
                                 worker_init_fn=seed_worker, generator=test_generator,
                                 **kwargs)
        return train_loader, test_loader

    def generate(self):
        N = 100
        samples_list = super(MST_3modalities, self).generate(N)
        return [samples.data.cpu().view(N, *samples.size()[1:]) for samples in samples_list]

    def generate_for_calculating_unconditional_coherence(self, N):
        samples_list = super(MST_3modalities, self).generate(N)
        return [samples.data.cpu() for samples in samples_list]

    def generate_for_fid(self, savedir, num_samples, tranche):
        N = num_samples
        samples_list = super(MST_3modalities, self).generate(N)
        for i, samples in enumerate(samples_list):
            if i not in FID_MODALITIES:  # Skip non-image modalities (Text)
                continue
            samples = samples.data.cpu()
            for image in range(samples.size(0)):
                img = samples[image]
                if img.dim() == 3 and img.size(0) == 1:
                    img = img.repeat(3, 1, 1)  # Convert grayscale to 3-channel for FID
                save_image(img, '{}/random/m{}/{}_{}.png'.format(savedir, i, tranche, image))

    def reconstruct_for_fid(self, data, savedir, i):
        recons_mat = super(MST_3modalities, self).reconstruct_and_cross_reconstruct([d for d in data])
        for r, recons_list in enumerate(recons_mat):
            for o, recon in enumerate(recons_list):
                if o not in FID_MODALITIES:  # Skip non-image modalities (Text) as target
                    continue
                recon = recon.squeeze(0).cpu()
                for image in range(recon.size(0)):
                    img = recon[image]
                    if img.dim() == 3 and img.size(0) == 1:
                        img = img.repeat(3, 1, 1)
                    save_image(img, '{}/m{}/m{}/{}_{}.png'.format(savedir, r, o, image, i))

    def cross_generate(self, data):
        N = 10
        NUM_VAES = len(self.vaes)
        recon_triess = [[[] for i in range(NUM_VAES)] for j in range(NUM_VAES)]
        outputss = [[[] for i in range(NUM_VAES)] for j in range(NUM_VAES)]

        for i in range(10):
            recons_mat = super(MST_3modalities, self).reconstruct_and_cross_reconstruct([d[:N] for d in data])
            for r, recons_list in enumerate(recons_mat):
                for o, recon in enumerate(recons_list):
                    recon = recon.squeeze(0)
                    recon_triess[r][o].append(recon.detach().cpu())
        for r, recons_list in enumerate(recons_mat):
            for o, recon in enumerate(recons_list):
                outputss[r][o] = torch.cat([data[o][:N].detach().cpu()] + recon_triess[r][o], dim=0)
        return outputss
