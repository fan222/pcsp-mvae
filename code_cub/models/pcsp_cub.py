"""PCSP-MVAE on paired CUB image/caption data.

The modality backbones/decoders are the same CUB 64x64 networks used by the
controlled MMVAE+ benchmark. PCSP's shared feature-space prototype prior and
training schedule follow code_polymnist/models/mmvae.py and mmvae_polymnist.py.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.distributions as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

from dataset_CUB import CUBPaired, CUBSentences
from utils import plot_text_as_image_tensor
from .encoder_decoder_blocks.resnet_cub_image import EncoderImg, DecoderImg
from .encoder_decoder_blocks.cnn_cub_text import Enc as TextEncoder, Dec as TextDecoder


def _normal_scale(raw):
    # CUB's controlled MMVAE+ protocol uses Normal posterior/priors. The
    # original PCSP PolyMNIST run uses Laplace and its softmax scale mapping;
    # preserve the shared-prior algorithm while matching CUB's Normal family.
    # Keep posterior/prior scales away from zero. The repository-wide eta is
    # intended for other likelihoods and is too small to stabilize Normal
    # log-density gradients (1e-20).
    return F.softplus(raw) + 1e-4


class CUBModality(nn.Module):
    """Unimodal posterior with the shared z heads supplied by PCSP_CUB."""
    def __init__(self, params, modality, shared_mu_z, shared_lv_z):
        super().__init__()
        self.params = params
        self.modality = modality
        self.is_text = modality == 'text'
        self.px_u = dist.OneHotCategorical if self.is_text else dist.Laplace
        self.qu_x = dist.Normal
        if self.is_text:
            self.encoder = TextEncoder(params.latent_dim_w, params.latent_dim_z, 'Normal')
            # PCSP uses one shared pair of z heads across modalities; remove the
            # modality-local z heads retained in the common MMVAE+ backbone.
            del self.encoder.c1_z
            del self.encoder.c2_z
            self.decoder = TextDecoder(params.latent_dim_w, params.latent_dim_z)
            self.input_feature_dim = 8192
            vocab_path = Path(params.datadir) / 'oc_3_msl_32' / 'cub.vocab'
            if not vocab_path.is_file():
                CUBSentences(params.datadir, split='train', one_hot=True,
                             transpose=False, max_sequence_length=32)
            self.i2w = json.loads(vocab_path.read_text(encoding='utf-8'))['i2w']
            if len(self.i2w) != 1590:
                raise ValueError(f'Expected 1590 CUB vocabulary entries, found {len(self.i2w)}')
            self.maxSentLen = 32
            self.llik_scaling = params.llik_scaling_sent
        else:
            self.encoder = EncoderImg(params.latent_dim_w, params.latent_dim_z, dist='Normal')
            del self.encoder.fc_mu_z
            del self.encoder.fc_lv_z
            self.decoder = DecoderImg(params.latent_dim_w + params.latent_dim_z)
            self.input_feature_dim = 1024
            self.llik_scaling = 32.0 / (3 * 64 * 64)
        self.fc_mu_z = shared_mu_z
        self.fc_lv_z = shared_lv_z
        self._pw_mu = nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False)
        self._pw_raw_scale = nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=True)
        self.register_buffer('standard_w_mu', torch.zeros(1, params.latent_dim_w))
        self.register_buffer('standard_w_scale', torch.ones(1, params.latent_dim_w))

    def encode_features(self, value):
        if self.is_text:
            out_w, out_z = self.encoder.extract_features(value)
            mu_w = self.encoder.c1_w(out_w)
            raw_w = self.encoder.c2_w(out_w)
        else:
            out_w = self.encoder.resnet_w(self.encoder.conv_img_w(value)).flatten(1)
            out_z = self.encoder.resnet_z(self.encoder.conv_img_z(value)).flatten(1)
            mu_w = self.encoder.fc_mu_w(out_w)
            raw_w = self.encoder.fc_lv_w(out_w)
        if out_z.shape[-1] != self.fc_mu_z.in_features:
            raise ValueError(f'{self.modality} shared feature must be 1024-D, got {out_z.shape[-1]}')
        mean = torch.cat((mu_w, self.fc_mu_z(out_z)), dim=-1)
        scale = torch.cat((_normal_scale(raw_w), _normal_scale(self.fc_lv_z(out_z))), dim=-1)
        return out_w, out_z, mean, scale

    def forward(self, value, K=1):
        out_w, out_z, mean, scale = self.encode_features(value)
        posterior = self.qu_x(mean, scale)
        latent = posterior.rsample(torch.Size([K]))
        likelihood = self.px_u(*self.decoder(latent))
        return posterior, likelihood, latent, out_w, out_z

    @property
    def learned_private_prior(self):
        return self._pw_mu, _normal_scale(self._pw_raw_scale)

    @property
    def standard_private_prior(self):
        return self.standard_w_mu, self.standard_w_scale

    def sample_private_for_cross(self, leading_shape, *, standard=False):
        params = self.standard_private_prior if standard else self.learned_private_prior
        # The prior parameters have singleton batch shape [1, latent_w], just
        # like PolyMNIST's pw.rsample(...).squeeze(2) implementation.
        return dist.Normal(*params).rsample(torch.Size(leading_shape)).squeeze(-2)


class PCSP_CUB(nn.Module):
    """Two-view PCSP-MVAE with a shared 40-component prototype-conditioned z prior."""
    def __init__(self, params, device):
        super().__init__()
        self.params = params
        self.device_spec = torch.device(device)
        self.pz = dist.Normal
        self.fc_mu_z = nn.Linear(1024, params.latent_dim_z)
        self.fc_lv_z = nn.Linear(1024, params.latent_dim_z)
        self.vaes = nn.ModuleList([
            CUBModality(params, 'image', self.fc_mu_z, self.fc_lv_z),
            CUBModality(params, 'text', self.fc_mu_z, self.fc_lv_z),
        ])
        self.number_components = params.prototypes_z
        self.input_size = 1024
        self.means_z = nn.Parameter(torch.zeros(self.number_components, self.input_size), requires_grad=False)
        self.register_buffer('prototype_initialized', torch.tensor(False))
        self.out_zs_accumulator = []
        self.modelName = 'PCSP_CUB'
        self._epoch = 0
        self.test_sentences = None

    def generate_pzx_params(self, feature):
        return self.fc_mu_z(feature), _normal_scale(self.fc_lv_z(feature))

    @property
    def standard_shared_prior(self):
        reference = self.means_z
        return reference.new_zeros(1, self.params.latent_dim_z), reference.new_ones(1, self.params.latent_dim_z)

    def set_epoch(self, epoch):
        self._epoch = int(epoch)

    def getDataLoaders(self, batch_size, shuffle=True, device=None):
        device = torch.device(device or self.device_spec)
        transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
        paired = []
        for split in ('train', 'test'):
            images = datasets.ImageFolder(str(Path(self.params.datadir) / split), transform=transform)
            sentences = CUBSentences(self.params.datadir, split=split, one_hot=True,
                                     transpose=False, max_sequence_length=32)
            paired.append(CUBPaired(images, sentences))
            if split == 'test':
                self.test_sentences = sentences
        kwargs = {'num_workers': 2, 'pin_memory': True} if device.type == 'cuda' else {}
        train = DataLoader(paired[0], batch_size=batch_size, shuffle=shuffle, **kwargs)
        test = DataLoader(paired[1], batch_size=batch_size, shuffle=False, **kwargs)
        return train, test

    def prototype_weight(self, epoch=None):
        """PCSP shared-prior transition: standard p(z) -> prototype p(z|c)."""
        epoch = self._epoch if epoch is None else int(epoch)
        warmup = self.params.warmup_epochs
        transition = self.params.transition_epochs
        return max(0.0, min(1.0, (epoch - warmup) / max(transition, 1)))

    def forward(self, data, K=1):
        posteriors, likelihoods, latents, shared_features = [], [], [], []
        for value, vae in zip(data, self.vaes):
            q, px, u, _, out_z = vae(value, K=K)
            posteriors.append(q)
            likelihoods.append(px)
            latents.append(u)
            shared_features.append(out_z)
        self._last_shared_features = shared_features

        # Nearest shared prototype minimizes sum_m ||h_m-c||^2, equivalent to
        # assigning the cross-modal mean feature to its nearest center.
        stacked = torch.stack(shared_features, dim=0)
        feature_mean = stacked.mean(dim=0)
        centers = self.means_z.detach()
        assignments = torch.cdist(feature_mean, centers).argmin(dim=1)
        nearest = centers[assignments]
        px_matrix = [[None for _ in self.vaes] for _ in self.vaes]
        for i in range(len(self.vaes)):
            px_matrix[i][i] = likelihoods[i]
        for source, source_latent in enumerate(latents):
            _, z = source_latent.split([self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
            for target, vae in enumerate(self.vaes):
                if source == target:
                    continue
                w = vae.sample_private_for_cross((source_latent.size(0), source_latent.size(1)))
                px_matrix[source][target] = vae.px_u(*vae.decoder(torch.cat((w, z), dim=-1)))
        return posteriors, px_matrix, latents, nearest, shared_features

    def log_prob_sz(self, nearest_features, z):
        # The selected prototype defines a conditional shared prior p(z|c_nn).
        mean, scale = self.generate_pzx_params(nearest_features.detach())
        return self.pz(mean, scale).log_prob(z).sum(-1)

    def initialize_prototypes(self, features):
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(f'Expected (N,1024) shared features; got {tuple(features.shape)}')
        if len(features) < self.number_components:
            raise ValueError('Need at least as many warm-up features as shared prototypes')
        estimator = KMeans(n_clusters=self.number_components, random_state=42, n_init=10)
        estimator.fit(features.detach().float().cpu().numpy())
        self.means_z.copy_(torch.as_tensor(estimator.cluster_centers_, device=self.means_z.device,
                                           dtype=self.means_z.dtype))
        self.prototype_initialized.fill_(True)

    @torch.no_grad()
    def accumulate_out_zs(self, features):
        # Average modalities for each paired observation; retain the batch
        # dimension (the PolyMNIST implementation clusters every observation).
        self.out_zs_accumulator.append(torch.stack([x.detach() for x in features], dim=0).mean(0).cpu())

    @torch.no_grad()
    def epoch_end_update_prototypes(self, momentum=0.5):
        if not self.out_zs_accumulator:
            return
        features = torch.cat(self.out_zs_accumulator, dim=0)
        self.out_zs_accumulator.clear()
        if len(features) < self.number_components:
            return
        estimator = KMeans(n_clusters=self.number_components, random_state=42,
                           init=self.means_z.detach().cpu().numpy(), n_init=1)
        estimator.fit(features.numpy())
        updated = torch.as_tensor(estimator.cluster_centers_, device=self.means_z.device,
                                  dtype=self.means_z.dtype)
        cost = torch.cdist(self.means_z, updated).pow(2).cpu().numpy()
        _, order = linear_sum_assignment(cost)
        matched = updated[torch.as_tensor(order, device=updated.device)]
        self.means_z.mul_(momentum).add_(matched, alpha=1.0-momentum)

    def reconstruct_and_cross_reconstruct_forw(self, data):
        posteriors, latents, likelihoods = [], [], []
        for value, vae in zip(data, self.vaes):
            q, px, u, _, _ = vae(value, K=1)
            posteriors.append(q); latents.append(u); likelihoods.append(px)
        matrix = [[None for _ in self.vaes] for _ in self.vaes]
        for i in range(2): matrix[i][i] = likelihoods[i]
        for source, latent in enumerate(latents):
            _, z = latent.split([self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)
            for target, vae in enumerate(self.vaes):
                if target != source:
                    w = vae.sample_private_for_cross((latent.size(0), latent.size(1)), standard=True)
                    matrix[source][target] = vae.px_u(*vae.decoder(torch.cat((w, z), dim=-1)))
        return posteriors, matrix, latents

    def self_and_cross_modal_generation_forward(self, data, K=1):
        if K != 1:
            raise ValueError('CUB benchmark generation requires K=1')
        return self.reconstruct_and_cross_reconstruct_forw(data)

    def generate_unconditional(self, N=100, coherence_calculation=False):
        with torch.no_grad():
            indices = torch.randint(self.number_components, (N,), device=self.means_z.device)
            feature = self.means_z[indices]
            mean_z, scale_z = self.generate_pzx_params(feature)
            z = self.pz(mean_z, scale_z).rsample().unsqueeze(1)
            outputs = []
            for vae in self.vaes:
                w = vae.sample_private_for_cross((N, 1), standard=True)
                px = vae.px_u(*vae.decoder(torch.cat((w, z), dim=-1)))
                outputs.append(px.mean.squeeze(1).detach().cpu())
        if coherence_calculation:
            return outputs
        return [make_grid(value if i == 0 else self._plot_sentences_as_tensor(value),
                          nrow=max(1, int(math.sqrt(N)))) for i, value in enumerate(outputs)]

    def _plot_sentences_as_tensor(self, probabilities):
        captions = self.decode_text(probabilities, self.vaes[1].i2w)
        return plot_text_as_image_tensor(captions, pixel_width=64, pixel_height=384)

    @staticmethod
    def decode_text(probabilities, vocabulary):
        captions = []
        for tokens in probabilities.argmax(-1).cpu().tolist():
            words = []
            for token in tokens:
                word = vocabulary[str(token)]
                if word == '<eos>': break
                if word not in ('<pad>', '<exc>', '<unk>'): words.append(word)
            captions.append(' '.join(words))
        return captions

    def self_and_cross_modal_generation(self, data, num=10, N=1):
        if N != 1: raise ValueError('Preview is single-sample; multi-sampler is disabled')
        from utils import get_mean
        with torch.no_grad():
            _, matrix, _ = self.self_and_cross_modal_generation_forward([x[:num] for x in data])
            results = [[None, None], [None, None]]
            for source in range(2):
                for target in range(2):
                    value = get_mean(matrix[source][target]).squeeze(0).cpu()
                    if target == 1: value = self._plot_sentences_as_tensor(value)
                    results[source][target] = make_grid(value, nrow=num)
            return results
