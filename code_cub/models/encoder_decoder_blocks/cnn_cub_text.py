import torch
from torch import nn
import torch.nn.functional as F
from utils import Constants

# Constants
maxSentLen = 32  # max length of any description for birds dataset
minOccur = 3
embeddingDim = 128
lenWindow = 3
fBase = 32
vocabSize = 1590
featureDim = 1024


# Classes
class Enc(nn.Module):
    """ Generate latent parameters for sentence data. """

    def __init__(self, latentDim_w, latentDim_z, dist):
        super(Enc, self).__init__()
        self.dist = dist
        self.embedding = nn.Linear(vocabSize, embeddingDim)
        self.enc_w = nn.Sequential(
            # input size: 1 x 32 x 128
            nn.Conv2d(1, fBase, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase),
            nn.ReLU(True),
            # size: (fBase) x 16 x 64
            nn.Conv2d(fBase, fBase * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase * 2),
            nn.ReLU(True),
            # size: (fBase * 2) x 8 x 32
            nn.Conv2d(fBase * 2, fBase * 4, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True)
        )
        self.enc_z = nn.Sequential(
            # input size: 1 x 32 x 128
            nn.Conv2d(1, fBase, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase),
            nn.ReLU(True),
            # size: (fBase) x 16 x 64
            nn.Conv2d(fBase, fBase * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase * 2),
            nn.ReLU(True),
            # size: (fBase * 2) x 8 x 32
            nn.Conv2d(fBase * 2, fBase * 4, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
            # # size: (fBase * 4) x 4 x 16
            nn.Conv2d(fBase * 4, fBase * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 8),
            nn.ReLU(True),
            # size: (fBase * 8) x 4 x 8
            nn.Conv2d(fBase * 8, fBase * 16, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 16),
            nn.ReLU(True),
            # 512 x 4 x 4 -> 64 x 4 x 4 -> common 1024-D feature.
            nn.Conv2d(fBase * 16, featureDim // 16, kernel_size=1),
            nn.Flatten(start_dim=1),
        )
        # Mean and scale heads take the identical feature vector in each branch.
        self.c1_w = nn.Linear(fBase * 16 * 16, latentDim_w)
        self.c2_w = nn.Linear(fBase * 16 * 16, latentDim_w)
        self.c1_z = nn.Linear(featureDim, latentDim_z)
        self.c2_z = nn.Linear(featureDim, latentDim_z)

    def extract_features(self, x):
        """Return differentiable pre-linear features without applying latent heads."""
        x_emb = self.embedding(x).unsqueeze(1)
        out_w = self.enc_w(x_emb).flatten(start_dim=1)
        out_z = self.enc_z(x_emb)
        return out_w, out_z

    def forward(self, x):
        out_w, out_z = self.extract_features(x)
        mu_w, lv_w = self.c1_w(out_w), self.c2_w(out_w)
        mu_z, lv_z = self.c1_z(out_z), self.c2_z(out_z)
        if self.dist == 'Normal':
            return torch.cat((mu_w, mu_z), dim=-1), \
                torch.cat((F.softplus(lv_w) + Constants.eta, F.softplus(lv_z) + Constants.eta), dim=-1)
        else:
            return torch.cat((mu_w, mu_z), dim=-1), \
                torch.cat((F.softmax(lv_w, dim=-1) * lv_w.size(-1) + Constants.eta,
                           F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)


class Dec(nn.Module):
    """ Generate a sentence given a sample from the latent space. """

    def __init__(self, latentDim_w, latentDim_z):
        super(Dec, self).__init__()
        self.fc_z = nn.Linear(latentDim_z, featureDim)
        self.dec_w = nn.Sequential(
            # Original MMVAE+ private decoder, unchanged.
            nn.ConvTranspose2d(latentDim_w, fBase * 16, 4, 1, 0, bias=True),
            nn.BatchNorm2d(fBase * 16),
            nn.ReLU(True),
            nn.ConvTranspose2d(fBase * 16, fBase * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(fBase * 8, fBase * 4, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True)
        )
        self.dec_z = nn.Sequential(
            # Reverse the encoder's channel projection while retaining the 4 x 4 grid.
            nn.ConvTranspose2d(featureDim // 16, fBase * 16, kernel_size=1),
            nn.BatchNorm2d(fBase * 16),
            nn.ReLU(True),
            # 512 x 4 x 4 -> 256 x 4 x 8.
            nn.ConvTranspose2d(fBase * 16, fBase * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 8),
            nn.ReLU(True),
            # 256 x 4 x 8 -> 128 x 4 x 16.
            nn.ConvTranspose2d(fBase * 8, fBase * 4, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
        )
        self.dec_h = nn.Sequential(
            nn.ConvTranspose2d(fBase * 8, fBase * 4, 3, 1, 1, bias=True),
            nn.BatchNorm2d(fBase * 4),
            nn.ReLU(True),
            # size: (fBase * 4) x 8 x 32
            nn.ConvTranspose2d(fBase * 4, fBase * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase * 2),
            nn.ReLU(True),
            # size: (fBase * 2) x 16 x 64
            nn.ConvTranspose2d(fBase * 2, fBase, 4, 2, 1, bias=True),
            nn.BatchNorm2d(fBase),
            nn.ReLU(True),
            # size: (fBase) x 32 x 128
            nn.ConvTranspose2d(fBase, 1, 4, 2, 1, bias=True),
            nn.ReLU(True)
            # Output size: 1 x 64 x 256
        )
        # inverts the 'embedding' module upto one-hotness
        self.toVocabSize = nn.Linear(embeddingDim, vocabSize)

        self.latent_dim_w = latentDim_w
        self.latent_dim_z = latentDim_z

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, u):
        leading_shape = u.shape[:-1]
        w, z = torch.split(u, [self.latent_dim_w, self.latent_dim_z], dim=-1)
        out_z = self.fc_z(z).reshape(-1, featureDim // 16, 4, 4)
        out_w = w.reshape(-1, self.latent_dim_w, 1, 1)
        hz = self.dec_z(out_z)
        hw = self.dec_w(out_w)
        h = torch.cat((hw, hz), dim=1)
        out = self.dec_h(h)
        out = out.reshape(-1, embeddingDim)
        # The softmax is key for this to work
        ret = [self.softmax(self.toVocabSize(out).reshape(*leading_shape, maxSentLen, vocabSize))]
        return ret
