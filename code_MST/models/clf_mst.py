import torch
import torch.nn as nn
import torch.nn.functional as F


class ClfImgMNIST(nn.Module):
    """MNIST image-to-digit classifier (1-channel input)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=4, stride=2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5, inplace=False)
        self.linear = nn.Linear(in_features=128, out_features=10, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.conv1(x)
        h = self.relu(h)
        h = self.conv2(h)
        h = self.relu(h)
        h = self.conv3(h)
        h = self.relu(h)
        h = self.dropout(h)
        h = h.view(h.size(0), -1)
        h = self.linear(h)
        out = self.sigmoid(h)
        return out


class ClfImgSVHN(nn.Module):
    """SVHN image-to-digit classifier (3-channel input)."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=0)
        self.bn4 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5, inplace=False)
        self.linear = nn.Linear(in_features=128, out_features=10, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        h = self.conv1(x)
        h = self.dropout(h)
        h = self.bn1(h)
        h = self.relu(h)
        h = self.conv2(h)
        h = self.dropout(h)
        h = self.bn2(h)
        h = self.relu(h)
        h = self.conv3(h)
        h = self.dropout(h)
        h = self.bn3(h)
        h = self.relu(h)
        h = self.conv4(h)
        h = self.dropout(h)
        h = self.bn4(h)
        h = self.relu(h)
        h = h.view(h.size(0), -1)
        h = self.linear(h)
        out = self.sigmoid(h)
        return out


class ResidualBlockEncoder(nn.Module):
    def __init__(self, channels_in, channels_out, kernelsize, stride, padding, dilation, downsample):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(channels_in)
        self.conv1 = nn.Conv1d(channels_in, channels_in, kernel_size=1, stride=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.bn2 = nn.BatchNorm1d(channels_in)
        self.conv2 = nn.Conv1d(channels_in, channels_out, kernel_size=kernelsize,
                               stride=stride, padding=padding, dilation=dilation)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out = residual + 0.3 * out
        return out


def make_res_block_encoder(channels_in, channels_out, kernelsize, stride, padding, dilation):
    downsample = None
    if (stride != 1) or (channels_in != channels_out) or dilation != 1:
        downsample = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, kernel_size=kernelsize,
                      stride=stride, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels_out)
        )
    return nn.Sequential(ResidualBlockEncoder(channels_in, channels_out, kernelsize,
                                              stride, padding, dilation, downsample))


class ClfText(nn.Module):
    """Text-to-digit classifier."""
    def __init__(self, flags):
        super().__init__()
        self.flags = flags
        self.conv1 = nn.Conv1d(flags.num_features, 2 * flags.dim, kernel_size=1)
        self.resblock_1 = make_res_block_encoder(2 * flags.dim, 3 * flags.dim,
                                                 kernelsize=4, stride=2, padding=1, dilation=1)
        self.resblock_4 = make_res_block_encoder(3 * flags.dim, 2 * flags.dim,
                                                 kernelsize=4, stride=2, padding=0, dilation=1)
        self.dropout = nn.Dropout(p=0.5, inplace=False)
        self.linear = nn.Linear(in_features=2 * flags.dim, out_features=10, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, len_seq, num_features)
        expected_len = getattr(self.flags, 'len_sequence', None)
        if x.dim() != 3 or x.size(-1) != self.flags.num_features:
            raise RuntimeError('Text classifier expected shape (B, len_seq, {}), got {}'.format(
                self.flags.num_features, tuple(x.size())))
        if expected_len is not None and x.size(1) != expected_len:
            raise RuntimeError('Text classifier expected sequence length {}, got shape {}'.format(
                expected_len, tuple(x.size())))
        x = x.transpose(-2, -1)  # (batch, num_features, len_seq)
        h = self.conv1(x)
        h = self.resblock_1(h)
        h = self.resblock_4(h)
        h = self.dropout(h)
        h = h.view(h.size(0), -1)
        h = self.linear(h)
        out = self.sigmoid(h)
        return out
