import sys
import random

import torch
import torch.utils.data as data

import warnings
from PIL import Image
import os
import os.path
import gzip
import numpy as np
import torch
import codecs

from text_utils import one_hot_encode
from text_utils import create_text_from_label_mnist
from text_utils import char2Index

digit_text_german = ['null', 'eins', 'zwei', 'drei', 'vier', 'fuenf', 'sechs', 'sieben', 'acht', 'neun']
digit_text_english = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']


def rand_match_on_idx(l1, idx1, l2, idx2, max_d=10000, dm=10, generator=None):
    _idx1, _idx2 = [], []
    for l in l1.unique():
        l_idx1, l_idx2 = idx1[l1 == l], idx2[l2 == l]
        n = min(l_idx1.size(0), l_idx2.size(0), max_d)
        l_idx1, l_idx2 = l_idx1[:n], l_idx2[:n]
        for _ in range(dm):
            _idx1.append(l_idx1[torch.randperm(n, generator=generator)])
            _idx2.append(l_idx2[torch.randperm(n, generator=generator)])
    return torch.cat(_idx1), torch.cat(_idx2)


class VisionDataset(data.Dataset):
    _repr_indent = 4

    def __init__(self, root):
        if isinstance(root, str):
            root = os.path.expanduser(root)
        self.root = root

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def extra_repr(self):
        return ""


class SVHNMNIST(VisionDataset):
    training_file_svhn_idx = 'train-ms-svhn-idx.pt'
    training_file_mnist_idx = 'train-ms-mnist-idx.pt'
    training_file_mnist = 'training.pt'
    training_file_svhn = 'train_32x32.mat'
    test_file_svhn_idx = 'test-ms-mnist-idx.pt'
    test_file_mnist_idx = 'test-ms-svhn-idx.pt'
    test_file_mnist = 'test.pt'
    test_file_svhn = 'test_32x32.mat'
    classes = ['0 - zero', '1 - one', '2 - two', '3 - three', '4 - four',
               '5 - five', '6 - six', '7 - seven', '8 - eight', '9 - nine']

    def __init__(self, dir_data, len_sequence, alphabet, train=True,
                 transform=None, target_transform=None, data_multiplications=20,
                 pairing_seed=0):
        super(SVHNMNIST, self).__init__(dir_data)
        self.dataset = 'MNIST_SVHN'
        self.dataset_mnist = 'MNIST'
        self.dataset_svhn = 'SVHN'
        self.len_sequence = len_sequence
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        self.alphabet = alphabet

        self.dir_svhn = os.path.join(self.root, self.dataset_svhn)
        print(self.dir_svhn)

        if not self._check_exists_mnist():
            raise RuntimeError('Dataset MNIST not found.')
        if not self._check_exists_svhn():
            raise RuntimeError('Dataset SVHN not found.')

        if self.train:
            id_file_svhn = self.training_file_svhn_idx
            id_file_mnist = self.training_file_mnist_idx
            data_file_svhn = self.training_file_svhn
            data_file_mnist = self.training_file_mnist
        else:
            id_file_svhn = self.test_file_svhn_idx
            id_file_mnist = self.test_file_mnist_idx
            data_file_svhn = self.test_file_svhn
            data_file_mnist = self.test_file_mnist

        import scipy.io as sio

        print(os.path.join(self.dir_svhn, data_file_svhn))
        loaded_mat = sio.loadmat(os.path.join(self.dir_svhn, data_file_svhn))

        self.data_svhn = loaded_mat['X']
        self.labels_svhn = loaded_mat['y'].astype(np.int64).squeeze()
        np.place(self.labels_svhn, self.labels_svhn == 10, 0)
        self.data_svhn = np.transpose(self.data_svhn, (3, 2, 0, 1))

        self.data_mnist, self.labels_mnist = torch.load(
            os.path.join(self.processed_folder, data_file_mnist))

        self.labels_svhn = torch.LongTensor(self.labels_svhn)
        mnist_l, mnist_li = self.labels_mnist.sort()
        svhn_l, svhn_li = self.labels_svhn.sort()
        pairing_generator = torch.Generator()
        pairing_generator.manual_seed(pairing_seed)
        self.mnist_idx, self.svhn_idx = rand_match_on_idx(
            mnist_l, mnist_li, svhn_l, svhn_li,
            max_d=10000, dm=data_multiplications,
            generator=pairing_generator)

    def __getitem__(self, index):
        idx_mnist = self.mnist_idx[index]
        idx_svhn = self.svhn_idx[index]
        img_svhn, target_svhn = self.data_svhn[idx_svhn], int(self.labels_svhn[idx_svhn])
        img_mnist, target_mnist = self.data_mnist[idx_mnist], int(self.labels_mnist[idx_mnist])

        img_svhn = Image.fromarray(np.transpose(img_svhn, (1, 2, 0)))
        img_mnist = Image.fromarray(img_mnist.numpy(), mode='L')

        if self.transform is not None:
            if self.transform[0] is not None:
                img_mnist = self.transform[0](img_mnist)
                img_svhn = self.transform[1](img_svhn)

        if target_mnist == target_svhn:
            text_target = create_text_from_label_mnist(
                self.len_sequence, target_mnist, self.alphabet)
        else:
            print(target_svhn)
            print(target_mnist)
            print('targets do not match...exit')
            sys.exit()

        if self.target_transform is not None:
            target = self.target_transform(target_mnist)
        else:
            target = target_mnist

        # Return list of modalities + label, matching code_polymnist convention
        batch = [img_mnist, img_svhn, text_target]
        return batch, target

    def __len__(self):
        return len(self.mnist_idx)

    @property
    def raw_folder(self):
        return os.path.join(self.root, self.dataset, 'raw')

    @property
    def processed_folder(self):
        return os.path.join(self.root, self.dataset_mnist, 'processed')

    @property
    def class_to_idx(self):
        return {_class: i for i, _class in enumerate(self.classes)}

    def _check_exists_mnist(self):
        return (os.path.exists(os.path.join(self.processed_folder,
                                            self.training_file_mnist)) and
                os.path.exists(os.path.join(self.processed_folder,
                                            self.test_file_mnist)))

    def _check_exists_svhn(self):
        return (os.path.exists(os.path.join(self.dir_svhn,
                                            self.training_file_svhn)) and
                os.path.exists(os.path.join(self.dir_svhn,
                                            self.test_file_svhn)))
