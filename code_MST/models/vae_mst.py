# MNIST-SVHN-Text model specification
# Encoders and decoders adapted from MoPoE-main and mmjsd-main reference implementations

import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from numpy import sqrt
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image, make_grid
import numpy as np
import os
from utils import Constants, categorical_likelihood
from .vae import VAE

# Data sizes for each modality
dataSize_mnist = torch.Size([1, 28, 28])
dataSize_svhn = torch.Size([3, 32, 32])


# =============================================================================
# MNIST Encoder
# =============================================================================
class EncMNIST(nn.Module):
    """Encoder for MNIST image data (1x28x28).
    Uses separate feature extractors for w (style) and z (content) latent spaces.
    """
    def __init__(self, ndim_w, ndim_z, input_size):
        super().__init__()
        self.hidden_dim = 400
        self.input_size = input_size

        # --- Separate feature extractor for w (style) ---
        self.enc_w = nn.Sequential(
            nn.Linear(784, self.hidden_dim), nn.ReLU(True)
        )
        self.fc_out_w = nn.Linear(self.hidden_dim, input_size)
        self.fc_mu_w = nn.Linear(self.input_size, ndim_w)
        self.fc_lv_w = nn.Linear(self.input_size, ndim_w)

        # --- Separate feature extractor for z (content) ---
        self.enc_z = nn.Sequential(
            nn.Linear(784, self.hidden_dim), nn.ReLU(True)
        )
        self.fc_out_z = nn.Linear(self.hidden_dim, input_size)

    def forward(self, x):
        h = x.view(*x.size()[:-3], -1)  # flatten image dims
        # w path
        h_w = self.enc_w(h)
        out_w = self.fc_out_w(h_w)
        mu_w = self.fc_mu_w(out_w)
        lv_w = self.fc_lv_w(out_w)
        # z path
        h_z = self.enc_z(h)
        out_z = self.fc_out_z(h_z)
        return out_z, mu_w, F.softmax(lv_w, dim=-1) * lv_w.size(-1) + Constants.eta


# =============================================================================
# MNIST Decoder
# =============================================================================
class DecMNIST(nn.Module):
    """Decoder for MNIST image data.
    Anti-symmetric to EncMNIST: ndim -> input_size -> hidden_dim -> 784
    mirrors encoder's 784 -> hidden_dim -> input_size -> ndim
    """
    def __init__(self, ndim, input_size):
        super().__init__()
        self.hidden_dim = 400
        self.fc1 = nn.Linear(ndim, input_size)        # mirror fc_mu_w/fc_lv_w
        self.fc2 = nn.Linear(input_size, self.hidden_dim)  # mirror fc_out_w/z
        self.fc3 = nn.Linear(self.hidden_dim, 784)      # mirror enc_w (Linear 784->400)
        self.relu = nn.ReLU(True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, u):
        # u: (K, batch, ndim)
        x_hat = self.fc1(u)       # -> input_size
        x_hat = self.fc2(x_hat)   # -> hidden_dim
        x_hat = self.relu(x_hat)  # mirror of ReLU after enc_w
        x_hat = self.sigmoid(self.fc3(x_hat))  # -> 784
        x_hat = x_hat.view(*u.size()[:2], *dataSize_mnist)  # (K, batch, 1, 28, 28)
        return x_hat, torch.tensor(0.75).to(u.device)


# =============================================================================
# SVHN Encoder
# =============================================================================
class EncSVHN(nn.Module):
    """Encoder for SVHN image data (3x32x32).
    Uses separate feature extractors for w (style) and z (content) latent spaces.
    """
    def __init__(self, ndim_w, ndim_z, input_size):
        super().__init__()
        self.input_size = input_size

        # --- Separate feature extractor for w (style) ---
        self.conv1_w = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.conv2_w = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3_w = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.conv4_w = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=0)
        self.fc_out_w = nn.Linear(128, input_size)
        self.fc_mu_w = nn.Linear(input_size, ndim_w)
        self.fc_lv_w = nn.Linear(input_size, ndim_w)

        # --- Separate feature extractor for z (content) ---
        self.conv1_z = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.conv2_z = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3_z = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.conv4_z = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=0)
        self.fc_out_z = nn.Linear(128, input_size)

        self.relu = nn.ReLU()

    def forward(self, x):
        # w path
        h_w = self.relu(self.conv1_w(x))
        h_w = self.relu(self.conv2_w(h_w))
        h_w = self.relu(self.conv3_w(h_w))
        h_w = self.relu(self.conv4_w(h_w))
        h_w = h_w.view(h_w.size(0), -1)
        out_w = self.fc_out_w(h_w)
        mu_w = self.fc_mu_w(out_w)
        lv_w = self.fc_lv_w(out_w)
        # z path
        h_z = self.relu(self.conv1_z(x))
        h_z = self.relu(self.conv2_z(h_z))
        h_z = self.relu(self.conv3_z(h_z))
        h_z = self.relu(self.conv4_z(h_z))
        h_z = h_z.view(h_z.size(0), -1)
        out_z = self.fc_out_z(h_z)
        return out_z, mu_w, F.softmax(lv_w, dim=-1) * lv_w.size(-1) + Constants.eta


# =============================================================================
# SVHN Decoder
# =============================================================================
class DecSVHN(nn.Module):
    """Decoder for SVHN image data.
    Anti-symmetric to EncSVHN: ndim -> input_size -> 128 -> reshape -> ConvT stack -> 3x32x32
    mirrors encoder's 3x32x32 -> Conv stack -> 128 -> input_size -> ndim
    """
    def __init__(self, ndim, input_size):
        super().__init__()
        self.fc1 = nn.Linear(ndim, input_size)      # mirror fc_mu_w/fc_lv_w
        self.fc2 = nn.Linear(input_size, 128)       # mirror fc_out_w/z
        self.conv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=1, padding=0)   # mirror conv4
        self.conv2 = nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1)    # mirror conv3
        self.conv3 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)    # mirror conv2
        self.conv4 = nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1)    # mirror conv1
        self.relu = nn.ReLU()

    def forward(self, u):
        # u: (K, batch, ndim)
        h = self.fc1(u)       # -> input_size
        h = self.fc2(h)       # -> 128
        h = h.view(-1, 128, 1, 1)  # (K*batch, 128, 1, 1)
        x_hat = self.relu(h)        # mirror of ReLU after conv4
        x_hat = self.conv1(x_hat)   # mirror conv4
        x_hat = self.relu(x_hat)    # mirror of ReLU after conv3
        x_hat = self.conv2(x_hat)  # mirror conv3
        x_hat = self.relu(x_hat)   # mirror of ReLU after conv2
        x_hat = self.conv3(x_hat)  # mirror conv2
        x_hat = self.relu(x_hat)   # mirror of ReLU after conv1
        x_hat = self.conv4(x_hat)  # mirror conv1 (K*batch, 3, 32, 32)
        x_hat = x_hat.view(*u.size()[:2], *x_hat.size()[1:])  # (K, batch, 3, 32, 32)
        return x_hat, torch.tensor(0.75).to(u.device)


# =============================================================================
# Text Encoder
# =============================================================================
class FeatureEncText(nn.Module):
    """Feature encoder for text data."""
    def __init__(self, dim, num_features):
        super().__init__()
        self.dim = dim
        self.conv1 = nn.Conv1d(num_features, 2 * dim, kernel_size=1)
        self.conv2 = nn.Conv1d(2 * dim, 2 * dim, kernel_size=4, stride=2, padding=1)
        self.conv5 = nn.Conv1d(2 * dim, 2 * dim, kernel_size=4, stride=2, padding=0)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.transpose(-2, -1)
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.relu(out)
        out = self.conv5(out)
        out = self.relu(out)
        h = out.view(-1, 2 * self.dim)
        return h


class EncText(nn.Module):
    """Encoder for text data (len_sequence x num_features).
    Uses separate feature extractors for w (style) and z (content) latent spaces.
    """
    def __init__(self, ndim_w, ndim_z, input_size, dim, num_features):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        # Separate feature extractors for w and z
        self.feature_enc_w = FeatureEncText(dim, num_features)
        self.feature_enc_z = FeatureEncText(dim, num_features)

        # Project features to common dimension (symmetric for w and z)
        self.fc_out_w = nn.Linear(2 * dim, input_size)
        self.fc_out_z = nn.Linear(2 * dim, input_size)
        # Style (w) parameters
        self.fc_mu_w = nn.Linear(input_size, ndim_w)
        self.fc_lv_w = nn.Linear(input_size, ndim_w)

    def forward(self, x):
        # w path
        h_w = self.feature_enc_w(x)
        out_w = self.fc_out_w(h_w)
        mu_w = self.fc_mu_w(out_w)
        lv_w = self.fc_lv_w(out_w)
        # z path
        h_z = self.feature_enc_z(x)
        out_z = self.fc_out_z(h_z)
        return out_z, mu_w, F.softmax(lv_w, dim=-1) * lv_w.size(-1) + Constants.eta


# =============================================================================
# Text Decoder
# =============================================================================
class DecText(nn.Module):
    """Decoder for text data. Returns raw logits for OneHotCategorical.
    Anti-symmetric to EncText: ndim -> input_size -> 2*dim -> reshape -> ConvT stack -> (8, num_features)
    mirrors encoder's (8, nf) -> FeatureEncText -> 2*dim -> input_size -> ndim
    """
    def __init__(self, ndim, dim, num_features, input_size):
        super().__init__()
        self.dim = dim
        self.fc1 = nn.Linear(ndim, input_size)          # mirror fc_mu_w/fc_lv_w
        self.fc2 = nn.Linear(input_size, 2 * dim)       # mirror fc_out_w/z
        self.conv1 = nn.ConvTranspose1d(2 * dim, 2 * dim, kernel_size=4, stride=1, padding=0)   # mirror conv5
        self.conv2 = nn.ConvTranspose1d(2 * dim, 2 * dim, kernel_size=4, stride=2, padding=1)   # mirror conv2
        self.conv_last = nn.Conv1d(2 * dim, num_features, kernel_size=1)                        # mirror conv1
        self.relu = nn.ReLU()

    def forward(self, u):
        # u: (K, batch, ndim)
        h = self.fc1(u)       # -> input_size
        h = self.fc2(h)       # -> 2*dim
        h = h.view(-1, 2 * self.dim, 1)  # (K*batch, 2*dim, 1)
        x_hat = self.relu(h)           # mirror of ReLU after conv5
        x_hat = self.conv1(x_hat)      # mirror conv5 -> (K*batch, 2*dim, 4)
        x_hat = self.relu(x_hat)       # mirror of ReLU after conv2
        x_hat = self.conv2(x_hat)      # mirror conv2 -> (K*batch, 2*dim, 8)
        x_hat = self.relu(x_hat)       # mirror of ReLU after conv1
        x_hat = self.conv_last(x_hat)  # mirror conv1 -> (K*batch, num_features, 8)
        # Raw logits (no LogSoftmax); OneHotCategorical handles via logits kwarg
        x_hat = x_hat.transpose(-2, -1)  # (K*batch, 8, num_features)
        x_hat = x_hat.view(*u.size()[:2], *x_hat.size()[1:])  # (K, batch, 8, num_features)
        return (x_hat,)  # return tuple for * unpacking


# =============================================================================
# VAE subclasses for each modality
# =============================================================================
class MNISTVAE(VAE):
    """VAE for MNIST modality."""
    def __init__(self, params, fc_mu_z, fc_lv_z):
        super(MNISTVAE, self).__init__(
            dist.Laplace,  # prior
            dist.Laplace,  # likelihood
            dist.Laplace,  # posterior
            EncMNIST(params.latent_dim_w, params.latent_dim_z, params.input_size),
            DecMNIST(params.latent_dim_w + params.latent_dim_z, params.input_size),
            params
        )
        self.fc_mu_z = fc_mu_z
        self.fc_lv_z = fc_lv_z
        self._pu_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False)
        ])
        grad_w = {'requires_grad': params.learn_prior_w_mst}
        self._pw_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), **grad_w)
        ])
        self._pw01_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False)
        ])
        self.modelName = 'mst_mnist'
        self.dataSize = dataSize_mnist
        self.llik_scaling = 1.0
        self.params = params

    @property
    def pu_params(self):
        return self._pu_params[0], F.softmax(self._pu_params[1], dim=1) * self._pu_params[1].size(-1)

    @property
    def pw_params(self):
        return self._pw_params[0], F.softmax(self._pw_params[1], dim=1) * self._pw_params[1].size(-1)

    @property
    def pw01_params(self):
        return self._pw01_params[0], F.softmax(self._pw01_params[1], dim=1) * self._pw01_params[1].size(-1)


class SVHNVAE(VAE):
    """VAE for SVHN modality."""
    def __init__(self, params, fc_mu_z, fc_lv_z):
        super(SVHNVAE, self).__init__(
            dist.Laplace,  # prior
            dist.Laplace,  # likelihood
            dist.Laplace,  # posterior
            EncSVHN(params.latent_dim_w, params.latent_dim_z, params.input_size),
            DecSVHN(params.latent_dim_w + params.latent_dim_z, params.input_size),
            params
        )
        self.fc_mu_z = fc_mu_z
        self.fc_lv_z = fc_lv_z
        self._pu_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False)
        ])
        grad_w = {'requires_grad': params.learn_prior_w_mst}
        self._pw_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), **grad_w)
        ])
        self._pw01_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False)
        ])
        self.modelName = 'mst_svhn'
        self.dataSize = dataSize_svhn
        self.llik_scaling = 1.0
        self.params = params

    @property
    def pu_params(self):
        return self._pu_params[0], F.softmax(self._pu_params[1], dim=1) * self._pu_params[1].size(-1)

    @property
    def pw_params(self):
        return self._pw_params[0], F.softmax(self._pw_params[1], dim=1) * self._pw_params[1].size(-1)

    @property
    def pw01_params(self):
        return self._pw01_params[0], F.softmax(self._pw01_params[1], dim=1) * self._pw01_params[1].size(-1)


class TextVAE(VAE):
    """VAE for Text modality. Uses OneHotCategorical likelihood."""
    def __init__(self, params, fc_mu_z, fc_lv_z):
        super(TextVAE, self).__init__(
            dist.Laplace,               # prior (for w and u)
            categorical_likelihood,     # likelihood (OneHotCategorical with logits)
            dist.Laplace,               # posterior
            EncText(params.latent_dim_w, params.latent_dim_z, params.input_size,
                    params.dim, params.num_features),
            DecText(params.latent_dim_w + params.latent_dim_z,
                    params.dim, params.num_features, params.input_size),
            params
        )
        self.fc_mu_z = fc_mu_z
        self.fc_lv_z = fc_lv_z
        self._pu_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w + params.latent_dim_z), requires_grad=False)
        ])
        grad_w = {'requires_grad': params.learn_prior_w_mst}
        self._pw_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), **grad_w)
        ])
        self._pw01_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, params.latent_dim_w), requires_grad=False)
        ])
        self.modelName = 'mst_text'
        self.dataSize = torch.Size([params.len_sequence, params.num_features])
        self.llik_scaling = 1.0
        self.params = params

    @property
    def pu_params(self):
        return self._pu_params[0], F.softmax(self._pu_params[1], dim=1) * self._pu_params[1].size(-1)

    @property
    def pw_params(self):
        return self._pw_params[0], F.softmax(self._pw_params[1], dim=1) * self._pw_params[1].size(-1)

    @property
    def pw01_params(self):
        return self._pw01_params[0], F.softmax(self._pw01_params[1], dim=1) * self._pw01_params[1].size(-1)
