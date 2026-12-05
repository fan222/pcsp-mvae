import argparse
import os
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


def balanced_indices(labels, per_class, seed):
    rng = np.random.default_rng(seed)
    labels_np = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(labels_np == label)
        if candidates.size < per_class:
            raise RuntimeError(
                f'Class {label} has only {candidates.size} samples, need {per_class}.'
            )
        selected.append(rng.choice(candidates, size=per_class, replace=False))
    return np.concatenate(selected)


def subset_mnist(src_file, dst_file, per_class, seed):
    data, labels = torch.load(src_file)
    idx_np = balanced_indices(labels, per_class, seed)
    idx = torch.as_tensor(idx_np, dtype=torch.long)
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save((data[idx].clone(), labels[idx].clone()), dst_file)
    return idx_np.size


def subset_svhn(src_file, dst_file, per_class, seed):
    loaded = sio.loadmat(src_file)
    x = loaded['X']
    labels = loaded['y'].astype(np.int64).squeeze()
    labels[labels == 10] = 0
    idx = balanced_indices(labels, per_class, seed)

    subset = {key: value for key, value in loaded.items() if not key.startswith('__')}
    subset['X'] = x[:, :, :, idx].copy()
    subset['y'] = labels[idx].reshape(-1, 1).copy()
    subset['y'][subset['y'] == 0] = 10

    dst_file.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(dst_file, subset)
    return idx.size


def main():
    parser = argparse.ArgumentParser(description='Create a small MNIST-SVHN-Text debug dataset.')
    parser.add_argument('--src', default=r'D:\github_repo\data_mnistsvhntext',
                        help='source full MNIST-SVHN-Text data directory')
    parser.add_argument('--dst', default=r'D:\github_repo\EM_coherence_MST\data_mnistsvhntext_debug',
                        help='destination debug data directory')
    parser.add_argument('--train-per-class', type=int, default=60)
    parser.add_argument('--test-per-class', type=int, default=12)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.exists():
        raise RuntimeError(f'Source data directory does not exist: {src}')

    counts = {}
    counts['mnist_train'] = subset_mnist(
        src / 'MNIST' / 'processed' / 'training.pt',
        dst / 'MNIST' / 'processed' / 'training.pt',
        args.train_per_class,
        args.seed,
    )
    counts['mnist_test'] = subset_mnist(
        src / 'MNIST' / 'processed' / 'test.pt',
        dst / 'MNIST' / 'processed' / 'test.pt',
        args.test_per_class,
        args.seed + 1,
    )
    counts['svhn_train'] = subset_svhn(
        src / 'SVHN' / 'train_32x32.mat',
        dst / 'SVHN' / 'train_32x32.mat',
        args.train_per_class,
        args.seed + 2,
    )
    counts['svhn_test'] = subset_svhn(
        src / 'SVHN' / 'test_32x32.mat',
        dst / 'SVHN' / 'test_32x32.mat',
        args.test_per_class,
        args.seed + 3,
    )

    print(f'Created debug dataset at: {dst}')
    for name, count in counts.items():
        print(f'{name}: {count}')
    print('With batch_size=6 and data_multiplications=1: train batches=100, test batches=20.')
    print('With the current default data_multiplications=20: train batches=2000, test batches=400.')


if __name__ == '__main__':
    main()
