# PCSP-MVAE Release Code

This directory contains the release implementations used for the three
benchmarks in the paper:

- `code_polymnist`: five-modality PolyMNIST.
- `code_MST`: MNIST-SVHN-Text (MST).
- `code_cub`: CUB Image-Captions.

The training entry points report the coherence and generation-quality metrics
used in the paper. Test-set loss is not evaluated or logged by the release
entry points, and the training-time t-SNE diagnostic has been removed.

## Reproducibility

Pass `--seed N` to use a fixed training seed. If `--seed` is omitted, the
program generates a random seed at startup and prints it; the actual value is
also stored in the run configuration and encoded in the run directory name.
Use the printed seed to reproduce a run.

The MST `--pairing-seed` controls the fixed MNIST-SVHN pairing and is separate
from the training seed. It defaults to `0`.

## PolyMNIST

From `code_polymnist`, run for example:

```bash
python main_polymnist.py --tmpdir PATH_TO_POLYMNIST_DATA \
  --pretrained_clfs_dir PATH_TO_CLASSIFIERS --seed 1
```

The script trains PCSP-MVAE, saves checkpoints and TensorBoard logs, and
computes conditional coherence, unconditional coherence, and conditional and
unconditional FID for the image modalities.

## MNIST-SVHN-Text

From `code_MST`, run:

```bash
python main_mst.py --tmpdir PATH_TO_MST_DATA \
  --pretrained-clfs-dir PATH_TO_CLASSIFIERS --seed 1
```

The evaluation includes conditional/unconditional coherence and FID for the
image modalities. Text is used for multimodal training and coherence, but FID
is only defined for MNIST and SVHN.

## CUB Image-Captions

From `code_cub`, run:

```bash
python train_PCSP_CUB.py --datadir PATH_TO_CUB_DATA \
  --fixed-pairs PATH_TO_FIXED_PAIRS.csv \
  --clip-path PATH_TO_CLIP_CHECKPOINT --device cuda:0 --seed 1
```

The CUB evaluator computes conditional and unconditional KID, paired CLIP
similarity, and class-level retrieval metrics. `--eval-seed` remains separate
from the training seed so that evaluation sampling and fixed test protocols
can be held constant across training runs.

## Dependencies and paths

Install the packages required by the selected benchmark. CUB provides a
benchmark-specific `requirements.txt`; PolyMNIST and MST additionally require
PyTorch, torchvision, NumPy, SciPy, scikit-learn, Pillow, TensorBoard, and the
packages needed by their local data loaders. Download the benchmark data,
pretrained classifiers, Inception weights, and (for CUB) CLIP weights before
training. Relative paths in the scripts follow the original experiment
layout; explicit command-line paths are recommended for a release run.

Dataset sources:

- PolyMNIST: [MMVAE+ repository](https://github.com/epalu/mmvaeplus).
- MNIST-SVHN-Text (MST) and CUB Image-Captions: [release data folder](https://drive.google.com/drive/folders/1RZVZivJ8sJCw4Nze4UygfUgwNbB7YTSN?usp=drive_link).

Each run writes its command-line configuration (`args.json` and `args.rar`),
training log, checkpoints, and TensorBoard scalars below the selected output
directory.
