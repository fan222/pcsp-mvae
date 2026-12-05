# Base VAE class definition

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import Constants
from utils import get_mean


class VAE(nn.Module):
    def __init__(self, prior_dist, likelihood_dist, post_dist, enc, dec, params):
        super(VAE, self).__init__()
        self.pu = prior_dist
        self.pw = prior_dist
        self.px_u = likelihood_dist
        self.qu_x = post_dist
        self.enc = enc
        self.dec = dec
        self.modelName = None
        self.params = params
        self._pu_params = None  # defined in subclass
        self._qu_x_params = None  # populated in `forward`
        self.llik_scaling = 1.0

        self._pw_params = None # defined in subclass

    @property
    def pu_params(self):
        return self._pu_params

    @property
    def pw_params(self):
        return self._pw_params

    @property
    def qu_x_params(self):
        if self._qu_x_params_mean is None:
            raise NameError("qu_x params not initalised yet!")
        return self._qu_x_params_mean, self._qu_x_params_lv

    @staticmethod
    def getDataLoaders(batch_size, shuffle=True, device="cuda"):
        # handle merging individual datasets appropriately in sub-class
        raise NotImplementedError

    def forward(self, x, K=1):
        self.out_z, self._qw_x_params_mean, self._qw_x_params_lv = self.enc(x)
        self._qu_x_params_mean = torch.cat((self._qw_x_params_mean, self.fc_mu_z(self.out_z)), dim=-1)
        lv_z = self.fc_lv_z(self.out_z)
        self._qu_x_params_lv = torch.cat((self._qw_x_params_lv + Constants.eta,
                          F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)
        qu_x = self.qu_x(self._qu_x_params_mean, self._qu_x_params_lv)
        us = qu_x.rsample(torch.Size([K]))
        px_u = self.px_u(*self.dec(us))
        return qu_x, px_u, us, self.out_z
