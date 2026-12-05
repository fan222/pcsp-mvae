# PCSP-MVAE on CUB

This package adapts PCSP-MVAE from `code_polymnist` to the paired CUB
image-caption benchmark. It retains PCSP's shared-latent prototype-conditioned
prior, nearest-prototype feature assignment, warm-up/transition objective, and
epoch-level KMeans prototype updates. It does **not** use MVP's modality-private
prototype banks or private-prototype warm-up.

The image and text encoders/decoders are the 64x64 CUB blocks used by
`local_mmvaeplus_cub`. Their shared pre-head feature vectors are both 1024-D;
PCSP's shared z mean/scale heads are tied across modalities and map those
features to `latent_dim_z`. The modality-private w heads remain modality-local.

## Controlled defaults

| Setting | Default |
|---|---:|
| objective / K | ELBO / 1 |
| batch size / epochs | 64 / 150 |
| evaluation and checkpoint interval | 50 epochs |
| beta | 2.5 |
| shared z prototypes | 40 |
| warm-up / transition | 15 / 6 epochs |
| latent dimensions (w / z) | 32 / 64 |
| device | `cuda:0` (`cuda:1` and `cpu` supported) |
| image resolution | 64 x 64 |
| evaluation pairs | fixed 2,933 test image-caption pairs |
| CLIP | local OpenAI CLIP ViT-B/16 weights |
| image quality metric | Inception KID, 100 subsets of 1,000 |

The standard shared prior is used for the first 15 epochs. Shared prototypes are
initialized with KMeans on paired image/text pre-head feature means from up to
80 randomly selected minibatches. Over the next 6 epochs, the shared-prior
log-density linearly transitions from the standard prior to the nearest-prototype
conditional prior. Thereafter, centers are re-estimated each epoch from up to 80
random minibatches and updated with Hungarian center matching plus 0.5 momentum.
These defaults proportionally scale the PolyMNIST schedule (25 warm-up and 10
transition epochs in a 250-epoch run) to the requested 150-epoch CUB run. Only
shared z has prototypes.

Run from this directory:

```bash
python -u train_PCSP_CUB.py --device cuda:0 --obj elbo --K 1 \
  --batch-size 64 --epochs 150 --eval-interval 50 --seed 1
```

Input defaults follow the server layout used by `local_mmvaeplus_cub`:

- data: `../../data_cub`
- fixed test-pair manifest: `../../data_cub/cub_test_fixed_pairs.csv`
- Inception weights: `../../data_ICLR_2/pt_inception-2015-12-05-6726825d.pth`
- CLIP weights: `../../data_cub/clip_vit_base_patch16`

The evaluation implementation and all its local dependencies are included here;
there is no need to upload `code_cub_clip`. TensorBoard and compact evaluation
reports are written under `outputs/PCSP_CUB/checkpoints/<run>/`. Checkpoints are
saved at epochs 50, 100 and 150 before their corresponding test evaluation.

Run a model/objective smoke test (no dataset or pretrained evaluator is loaded):

```bash
python -m unittest test_pcsp_cub.py
```
