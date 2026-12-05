import argparse
import datetime
import textwrap
import time
import sys
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
from torch import optim
import models
import objective
from utils import (Logger, Timer, save_model_light, save_vars,
                   unpack_data_mst, get_10_mst_samples, NonLinearLatent_Classifier, Constants)
import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from statistics import mean
from test_functions import (calculate_inception_features_for_gen_evaluation,
                            calculate_fid, classify_latent_representations,
                            FID_MODALITIES)
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image, make_grid
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression
from models.clf_mst import ClfImgMNIST, ClfImgSVHN, ClfText
from text_utils import tensor_to_text

TEXT_MODALITY = 2

parser = argparse.ArgumentParser(description='Multi-Modal VAEs - MNIST-SVHN-Text')
parser.add_argument('--experiment', type=str, default='mmvae_mst', metavar='E',
                    help='experiment name')
parser.add_argument('--model', type=str, default='mst_3modalities', metavar='M',
                    choices=[s[4:] for s in dir(models) if 'VAE_' in s],
                    help='model name')
parser.add_argument('--obj', type=str, default='iwae', metavar='O',
                    choices=['elbo_naive', 'elbo', 'iwae'],
                    help='objective to use (default: iwae)')
parser.add_argument('--K', type=int, default=1, metavar='K',
                    help='number of particles to use for iwae/dreg (default: 1)')
parser.add_argument('--batch-size', type=int, default=256, metavar='N',
                    help='batch size for data (default: 256)')
parser.add_argument('--epochs', type=int, default=150, metavar='E',
                    help='number of epochs to train (default: 150)')
parser.add_argument('--latent-dim-w', type=int, default=10, metavar='L',
                    help='latent dimensionality for w (default: 10)')
parser.add_argument('--latent-dim-z', type=int, default=10, metavar='L',
                    help='latent dimensionality for z (default: 10)')
parser.add_argument('--print-freq', type=int, default=600, metavar='f',
                    help='frequency with which to print stats (default: 600)')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disable CUDA use')
parser.add_argument('--seed', type=int, default=None, metavar='S',
                    help='random seed; omitted means generate a random seed')
parser.add_argument('--pairing-seed', type=int, default=0, metavar='PS',
                    help='fixed seed for MNIST-SVHN pairing indices (default: 0)')
parser.add_argument('--learn-prior-w-mst', action='store_true', default=True,
                    help='learn model prior parameters for w')
parser.add_argument('--beta', type=float, default=2.5, metavar='S',
                    help='beta weight (default: 2.5)')
# MST-specific args
parser.add_argument('--dim', type=int, default=64,
                    help='text encoder/decoder dimension')
parser.add_argument('--len-sequence', type=int, default=8,
                    help='length of text sequence')
parser.add_argument('--data-multiplications', type=int, default=20,
                    help='number of pairs per sample')
parser.add_argument('--input-size', type=int, default=128,
                    help='common out_z dimension for pseudo-input mechanism')
parser.add_argument('--number-components', type=int, default=20,
                    help='number of pseudo-input components')
parser.add_argument('--tmpdir', type=str, default='../../data_mnistsvhntext',
                    help='data directory')
parser.add_argument('--outputdir', type=str, default='./outputs',
                    help='output directory')
parser.add_argument('--inception-module-path', type=str,
                    default='../../data_ICLR_2/pt_inception-2015-12-05-6726825d.pth')
parser.add_argument('--pretrained-clfs-dir', type=str, default='../../data_mnistsvhntext/trained_clfs_mst',
                    help='directory with pretrained classifiers (empty to skip)')
parser.add_argument('--use-clf', action='store_true', default=True,
                    help='use pretrained classifiers for coherence evaluation')
parser.add_argument('--calc-fid', action='store_true', default=True,
                    help='calculate FID scores')

# args
args = parser.parse_args()
if args.seed is None:
    args.seed = random.SystemRandom().randrange(1, 2**32 - 1)
    print('No seed supplied; generated random seed:', args.seed)
flags_clf_lr = {'latdimu': args.latent_dim_z,
                'latdimw': args.latent_dim_w}

random.seed(args.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
np.random.seed(args.seed)

args.cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda:0" if args.cuda else "cpu")
args.no_cuda = not args.cuda

# Load alphabet
alphabet_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'alphabet.json')
with open(alphabet_path) as alphabet_file:
    alphabet = str(''.join(json.load(alphabet_file)))
args.alphabet = alphabet
args.num_features = len(alphabet)

modelC = getattr(models, 'VAE_{}'.format(args.model))
model = modelC(args, device).to(device)

if not args.experiment:
    args.experiment = model.modelName

# set up run path
runId = str(args.latent_dim_w) + '_' + str(args.latent_dim_z) + '_' + str(args.beta) + '_' + str(args.seed) + \
        '_' + time.strftime("%H-%M-%S-%m-%d", time.localtime())
experiment_dir = Path(os.path.join(args.outputdir, 'saved_models', args.experiment))
experiment_dir.mkdir(parents=True, exist_ok=True)
runPath = mkdtemp(prefix=runId, dir=str(experiment_dir))
sys.stdout = Logger('{}/run.log'.format(runPath))
print('Saving models and losses at:', runPath)
print('RunID:', runId)

NUM_VAES = len(model.vaes)
fid_path = os.path.join(args.outputdir, 'fids_' + os.path.basename(runPath))

# Save args
with open('{}/args.json'.format(runPath), 'w') as fp:
    json.dump({k: v for k, v in args.__dict__.items() if k != 'alphabet'}, fp)
torch.save(args, '{}/args.rar'.format(runPath))

# TensorBoard logging
tensorboard_log_dir = args.outputdir + "/runs/" + args.experiment + "/" + runId
writer = SummaryWriter(log_dir=tensorboard_log_dir)

objectives = objective

# Preparation for training
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                       lr=1e-3, amsgrad=True)
# Data loaders
train_loader, test_loader = model.getDataLoaders(args.batch_size, device=device)

# FID-specific shuffled eval loader: the paired test set is class-block-ordered (class 0 first)
# and test_loader is shuffle=False, so the first num_fid_samples would all be class 0. Use a
# shuffled loader for FID real-reference + reconstruction inputs so all 10 classes are covered.
# train/test loss still use the original test_loader (shuffle=False) and are unaffected.
eval_gen = torch.Generator(); eval_gen.manual_seed(args.seed)
eval_loader = DataLoader(test_loader.dataset, batch_size=args.batch_size,
                         shuffle=True, generator=eval_gen, num_workers=0)

# Define objective
objective1 = getattr(objectives, 'm1_' + args.obj)
objective2 = getattr(objectives, 'm2_' + args.obj)

# Cuda stuff
needs_conversion = not args.cuda
conversion_kwargs = {'map_location': lambda st, loc: st} if needs_conversion else {}

# Load pretrained classifiers for each modality
clfs = [None, None, None]
if args.use_clf and args.pretrained_clfs_dir:
    clf_classes = [ClfImgMNIST, ClfImgSVHN, lambda: ClfText(args)]
    clf_files = ['clf_m1', 'clf_m2', 'clf_m3']
    for idx in range(NUM_VAES):
        clf_path = os.path.join(args.pretrained_clfs_dir, clf_files[idx])
        if os.path.exists(clf_path):
            clfs[idx] = clf_classes[idx]()
            clfs[idx].load_state_dict(torch.load(clf_path, **conversion_kwargs))
            clfs[idx].eval()
            if args.cuda:
                clfs[idx].to(device)
        else:
            print(f'Warning: classifier file {clf_path} not found, skipping classifier for modality m{idx}')
all_clfs_available = args.use_clf and all(c is not None for c in clfs)


def prepare_for_classifier(modality_idx, samples):
    if modality_idx == 0:
        if samples.dim() != 4 or samples.size(1) != 1 or tuple(samples.shape[-2:]) != (28, 28):
            raise RuntimeError('MNIST classifier expected shape (B, 1, 28, 28), got {}'.format(
                tuple(samples.size())))
        return samples
    if modality_idx == 1:
        if samples.dim() != 4 or samples.size(1) != 3 or tuple(samples.shape[-2:]) != (32, 32):
            raise RuntimeError('SVHN classifier expected shape (B, 3, 32, 32), got {}'.format(
                tuple(samples.size())))
        return samples
    if samples.dim() == 4 and samples.size(0) == 1:
        samples = samples.squeeze(0)
    elif samples.dim() == 2:
        samples = samples.unsqueeze(0)
    if (samples.dim() != 3 or samples.size(1) != args.len_sequence
            or samples.size(-1) != args.num_features):
        raise RuntimeError('Text classifier expected shape (B, {}, {}), got {}'.format(
            args.len_sequence, args.num_features, tuple(samples.size())))
    token_sums = samples.sum(dim=-1, keepdim=True)
    expected_sums = torch.ones_like(token_sums)
    needs_softmax = samples.min().item() < -Constants.eta or not torch.allclose(
        token_sums, expected_sums, rtol=1e-3, atol=1e-3)
    if needs_softmax:
        samples = F.softmax(samples, dim=-1)
    return samples


def get_text_plot_font():
    if not hasattr(get_text_plot_font, 'font'):
        font_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'FreeSerif.ttf')
        try:
            get_text_plot_font.font = ImageFont.truetype(font_path, 38)
        except OSError:
            get_text_plot_font.font = ImageFont.load_default()
    return get_text_plot_font.font


def text_tensor_to_plot_image(text_tensor, img_size=torch.Size((3, 28, 28)),
                              w=128, h=128, linewidth=8):
    text_tensor = text_tensor.detach().cpu()
    if text_tensor.dim() == 2:
        text_tensor = text_tensor.unsqueeze(0)
    text_sample = ''.join(tensor_to_text(args.alphabet, text_tensor)[0]).translate({ord('*'): None})
    lines = textwrap.wrap(text_sample, width=linewidth) or ['']

    pil_img = transforms.ToPILImage()(torch.ones([img_size[0], w, h])).convert('RGB')
    draw = ImageDraw.Draw(pil_img)
    font = get_text_plot_font()
    line_heights = []
    for line in lines:
        if hasattr(font, 'getbbox'):
            bbox = font.getbbox(line)
            line_heights.append(max(1, bbox[3] - bbox[1]))
        else:
            line_heights.append(font.getsize(line)[1])
    y = max(0, (h - sum(line_heights)) / 2)
    for line, line_height in zip(lines, line_heights):
        draw.text((0, y), line, (0, 0, 0), font=font)
        y += line_height

    resample_filter = getattr(Image, 'Resampling', Image).BICUBIC
    resized = pil_img.resize((img_size[1], img_size[2]), resample_filter)
    if img_size[0] == 1:
        resized = resized.convert('L')
    return transforms.ToTensor()(resized)


def samples_to_tensorboard_batch(modality_idx, samples, img_size=None):
    samples = samples.detach().cpu()
    if modality_idx == TEXT_MODALITY:
        if img_size is None:
            img_size = torch.Size((3, 28, 28))
        return torch.stack([text_tensor_to_plot_image(samples[idx], img_size=img_size)
                            for idx in range(samples.size(0))], dim=0)
    if samples.dim() == 3:
        samples = samples.unsqueeze(1)
    if img_size is not None:
        if samples.size(1) == 1 and img_size[0] == 3:
            samples = samples.repeat(1, 3, 1, 1)
        elif samples.size(1) == 3 and img_size[0] == 1:
            samples = samples.mean(dim=1, keepdim=True)
        if tuple(samples.shape[-2:]) != tuple(img_size[1:]):
            samples = F.interpolate(samples, size=tuple(img_size[1:]), mode='bilinear', align_corners=False)
    return samples


def samples_to_tensorboard_grid(modality_idx, samples, nrow):
    batch = samples_to_tensorboard_batch(modality_idx, samples)
    return make_grid(batch, nrow=nrow)


def multimodal_samples_to_tensorboard_grid(samples_by_modality, nrow):
    plot_size = torch.Size((3, 28, 28))
    batches = [samples_to_tensorboard_batch(modality_idx, samples, img_size=plot_size)
               for modality_idx, samples in enumerate(samples_by_modality)]
    return make_grid(torch.cat(batches, dim=-1), nrow=nrow)


def cross_samples_to_tensorboard_grid(source_idx, target_idx, source_samples, target_samples, nrow):
    plot_size = torch.Size((3, 32, 32))
    source_originals = samples_to_tensorboard_batch(source_idx, source_samples[:nrow], img_size=plot_size)
    generated_targets = samples_to_tensorboard_batch(target_idx, target_samples[nrow:], img_size=plot_size)
    return make_grid(torch.cat([source_originals, generated_targets], dim=0), nrow=nrow)


def train(epoch, agg):
    model.train()
    b_loss = 0
    warmup_epoches = 25
    out_zs_list = []
    if epoch < warmup_epoches:
        for i, dataT in enumerate(train_loader):
            data, labels_batch = unpack_data_mst(dataT, device=device)
            optimizer.zero_grad()
            loss = -objective1(model, data, epoch, K=args.K, test=False)
            loss.backward()
            optimizer.step()
            b_loss += loss.item()
            if args.print_freq > 0 and i % args.print_freq == 0:
                print("iteration {:04d}: loss: {:6.3f}".format(i, loss.item() / args.batch_size))
    else:
        if epoch == warmup_epoches:
            with torch.no_grad():
                num_batches = len(train_loader)
                selected_indices = set(random.sample(range(num_batches), min(80, num_batches)))
                for i, dataT in enumerate(train_loader):
                    if i not in selected_indices:
                        continue
                    data, labels_batch = unpack_data_mst(dataT, device=device)
                    qu_xs, px_us, uss, Xz_nn, out_zs = model(data, K=args.K)

                    out_zs_stacked = torch.stack(out_zs, dim=0)
                    out_zs_mean = torch.mean(out_zs_stacked, dim=0)
                    out_zs_list.append(out_zs_mean)
                out_zs_list = torch.cat(out_zs_list, dim=0)
                model.initialize_pseudo_outz(out_zs_list)

        num_accumulate_batches = 80
        total_batches = len(train_loader)
        accumulate_indices = set(np.random.choice(total_batches, min(num_accumulate_batches, total_batches), replace=False))

        for i, dataT in enumerate(train_loader):
            data, labels_batch = unpack_data_mst(dataT, device=device)
            optimizer.zero_grad()
            loss = -objective2(model, data, epoch, K=args.K, test=False)
            loss.backward()
            optimizer.step()
            b_loss += loss.item()
            if args.print_freq > 0 and i % args.print_freq == 0:
                print("iteration {:04d}: loss: {:6.3f}".format(i, loss.item() / args.batch_size))
            with torch.no_grad():
                if i in accumulate_indices:
                    model.accumulate_out_zs()

        with torch.no_grad():
            if epoch > warmup_epoches and epoch % plot_epochs == 0:
                num_batches = len(train_loader)
                selected_indices = set(random.sample(range(num_batches), min(80, num_batches)))
                for i, dataT in enumerate(train_loader):
                    if i not in selected_indices:
                        continue
                    data, labels_batch = unpack_data_mst(dataT, device=device)
                    qu_xs, px_us, uss, Xz_nn, out_zs = model(data, K=args.K)

                    out_zs_stacked = torch.stack(out_zs, dim=0)
                    out_zs_mean = torch.mean(out_zs_stacked, dim=0)
                    out_zs_list.append(out_zs_mean)
                out_zs_list = torch.cat(out_zs_list, dim=0)

            model.epoch_end_update_means_z()

    out_zs_list = []
    epoch_loss = b_loss / len(train_loader.dataset)
    writer.add_scalar("Loss/train", epoch_loss, epoch)
    agg['train_loss'].append(epoch_loss)
    print('====> Epoch: {:03d} Train loss: {:.4f}'.format(epoch, agg['train_loss'][-1]))


def test(epoch, agg):
    model.eval()
    with torch.no_grad():
        test_selected_samples = get_10_mst_samples(test_loader.dataset,
                                                    num_testing_images=test_loader.dataset.__len__(), device=device)
        cg_samples = model.cross_generate(test_selected_samples)
        for i_mod in range(NUM_VAES):
            for j_mod in range(NUM_VAES):
                writer.add_image(tag='Cross_Generation/m{}/m{}'.format(i_mod, j_mod),
                                 img_tensor=cross_samples_to_tensorboard_grid(
                                     i_mod, j_mod, test_selected_samples[i_mod],
                                     cg_samples[i_mod][j_mod], nrow=10),
                                 global_step=epoch)


def cross_coherence():
    "Calculates cross-modal coherence"
    model.eval()
    corrs = [[0 for _ in range(NUM_VAES)] for _ in range(NUM_VAES)]
    total = 0
    with torch.no_grad():
        for i, dataT in enumerate(test_loader):
            data, targets = unpack_data_mst(dataT, device)
            total += targets.size(0)
            _, px_us, _ = model.reconstruct_and_cross_reconstruct_forw(data)
            for idx_srt in range(NUM_VAES):
                for idx_trg in range(NUM_VAES):
                    if clfs[idx_trg] is not None:
                        gen_data = px_us[idx_srt][idx_trg].mean.squeeze(0)
                        gen_data = prepare_for_classifier(idx_trg, gen_data)
                        clfs_results = torch.argmax(clfs[idx_trg](gen_data), dim=-1)
                        corrs[idx_srt][idx_trg] += (clfs_results == targets).sum().item()
        for idx_trgt in range(NUM_VAES):
            for idx_strt in range(NUM_VAES):
                corrs[idx_strt][idx_trgt] = corrs[idx_strt][idx_trgt] / total
        means_target = [0 for _ in range(NUM_VAES)]
        for idx_target in range(NUM_VAES):
            means_target[idx_target] = mean(
                [corrs[idx_start][idx_target] for idx_start in range(NUM_VAES) if idx_start != idx_target])
    return corrs, means_target, mean(means_target)


def unconditional_coherence_and_lr(clf_lr):
    "Evaluates unconditional coherence and latent classification accuracy"
    model.eval()
    can_compute_uncond = all(c is not None for c in clfs)
    correct = 0
    total = 0
    lr_acc_list = {'u': [[] for _ in range(NUM_VAES)],
                   'w': [[] for _ in range(NUM_VAES)],
                   'z': [[] for _ in range(NUM_VAES)]}
    accuracies_lr = {'u': {}, 'z': {}, 'w': {}}
    with torch.no_grad():
        for i, dataT in enumerate(test_loader):
            data, targets = unpack_data_mst(dataT, device)
            b_size = data[0].size(0)
            labels_batch = nn.functional.one_hot(targets, num_classes=10).float()
            labels = labels_batch.cpu().data.numpy().reshape(b_size, 10)
            if can_compute_uncond:
                # Unconditional coherence
                uncond_gens = model.generate_for_calculating_unconditional_coherence(b_size)
                uncond_gens = [elem.to(device) for elem in uncond_gens]
                clfs_resultss = []
                for idx_trg in range(NUM_VAES):
                    gen_data = prepare_for_classifier(idx_trg, uncond_gens[idx_trg])
                    clfs_results = torch.argmax(clfs[idx_trg](gen_data), dim=-1)
                    if idx_trg == 0:
                        total += b_size
                    clfs_resultss.append(clfs_results)
                clfs_resultss_tensor = torch.stack(clfs_resultss, dim=-1)
                for dim in range(clfs_resultss_tensor.size(0)):
                    if torch.unique(clfs_resultss_tensor[dim, :]).size(0) == 1:
                        correct += 1
            # Evaluate learnt representations
            if clf_lr is not None:
                latent_reps = []
                for v, vae in enumerate(model.vaes):
                    with torch.no_grad():
                        out_z, _qw_x_params_mean, _qw_x_params_lv = vae.enc(data[v])
                        _qu_x_params_mean = torch.cat((_qw_x_params_mean, vae.fc_mu_z(out_z)), dim=-1)
                        lv_z = vae.fc_lv_z(out_z)
                        _qu_x_params_lv = torch.cat((_qw_x_params_lv + Constants.eta,
                                          F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)
                        us_v = vae.qu_x(_qu_x_params_mean, _qu_x_params_lv).rsample()
                    ws_v, zs_v = torch.split(us_v, [args.latent_dim_w, args.latent_dim_z], dim=-1)
                    latent_reps.append([us_v.cpu().data.numpy(), ws_v.cpu().data.numpy(), zs_v.cpu().data.numpy()])
                accuracies = classify_latent_representations(clf_lr, latent_reps, labels)

                for m_idx in range(NUM_VAES):
                    lr_acc_list['u'][m_idx].append(np.mean(accuracies['m' + str(m_idx) + '_u']))
                    lr_acc_list['w'][m_idx].append(np.mean(accuracies['m' + str(m_idx) + '_w']))
                    lr_acc_list['z'][m_idx].append(np.mean(accuracies['m' + str(m_idx) + '_z']))

        uncond_coherence = correct / total if can_compute_uncond and total > 0 else None

        if clf_lr is None:
            return uncond_coherence, {}

        for key in ['u', 'w', 'z']:
            for m_idx in range(NUM_VAES):
                accuracies_lr[key]['m' + str(m_idx)] = mean(lr_acc_list[key][m_idx]) if lr_acc_list[key][m_idx] else 0.0
            accuracies_lr[key]['avg'] = mean([accuracies_lr[key]['m' + str(n)] for n in range(NUM_VAES)])

    return uncond_coherence, accuracies_lr


def classify_latents_nl(mod, epoch):
    model.eval()
    classifier_w = NonLinearLatent_Classifier(args.latent_dim_w).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer_w = optim.Adam(classifier_w.parameters(), lr=0.001)
    running_loss_w = 0.0
    print('\n====> Epoch: {:03d} '.format(epoch))
    for i, dataT in enumerate(train_loader):
        data, labels = unpack_data_mst(dataT, device=device)
        data_batch = data[mod]
        with torch.no_grad():
            out_z, _qw_x_params_mean, _qw_x_params_lv = model.vaes[mod].enc(data_batch)
            _qu_x_params_mean = torch.cat((_qw_x_params_mean, model.vaes[mod].fc_mu_z(out_z)), dim=-1)
            lv_z = model.vaes[mod].fc_lv_z(out_z)
            _qu_x_params_lv = torch.cat((_qw_x_params_lv + Constants.eta,
                              F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)
            us = model.vaes[mod].qu_x(_qu_x_params_mean, _qu_x_params_lv).rsample()
            ws, _ = torch.split(us, [args.latent_dim_w, args.latent_dim_z], dim=-1)
        optimizer_w.zero_grad()
        outputs_w = classifier_w(ws)
        loss_w = criterion(outputs_w, labels)
        loss_w.backward()
        optimizer_w.step()
        running_loss_w += loss_w.item()
    print('Finished Training, calculating test loss...')
    classifier_w.eval()
    total = 0
    correct_w = 0
    with torch.no_grad():
        for i, dataT in enumerate(test_loader):
            data, labels = unpack_data_mst(dataT, device=device)
            data_batch = data[mod]
            with torch.no_grad():
                out_z, _qw_x_params_mean, _qw_x_params_lv = model.vaes[mod].enc(data_batch)
                _qu_x_params_mean = torch.cat((_qw_x_params_mean, model.vaes[mod].fc_mu_z(out_z)), dim=-1)
                lv_z = model.vaes[mod].fc_lv_z(out_z)
                _qu_x_params_lv = torch.cat((_qw_x_params_lv + Constants.eta,
                                  F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)
                us = model.vaes[mod].qu_x(_qu_x_params_mean, _qu_x_params_lv).rsample()
                ws, _ = torch.split(us, [args.latent_dim_w, args.latent_dim_z], dim=-1)
            outputs_w = classifier_w(ws)
            _, predicted_w = torch.max(outputs_w.data, 1)
            total += labels.size(0)
            correct_w += (predicted_w == labels).sum().item()
    writer.add_scalar("Latent_classification_accuracy_nl_w/m{}".format(mod), (correct_w / total), global_step=epoch)


def save_real_for_fid(data, savedir, batch_idx):
    for modality_idx in FID_MODALITIES:
        samples = data[modality_idx].detach().cpu()
        for image_idx in range(samples.size(0)):
            img = samples[image_idx]
            if img.dim() == 3 and img.size(0) == 1:
                img = img.repeat(3, 1, 1)
            save_image(img, os.path.join(
                savedir, 'real', 'm{}'.format(modality_idx), '{}_{}.png'.format(batch_idx, image_idx)))


def calculate_fid_routine(fid_path, num_fid_samples, epoch):
    "Calculates FID scores"
    total_cond = 0
    for j in FID_MODALITIES:
        os.makedirs(os.path.join(fid_path, 'real', 'm{}'.format(j)), exist_ok=True)
        os.makedirs(os.path.join(fid_path, 'random', 'm{}'.format(j)), exist_ok=True)
    for source_idx in range(NUM_VAES):
        for target_idx in FID_MODALITIES:
            os.makedirs(os.path.join(fid_path, 'm{}'.format(source_idx), 'm{}'.format(target_idx)), exist_ok=True)
    with torch.no_grad():
        for tranche in range(num_fid_samples // 100):
            model.generate_for_fid(fid_path, 100, tranche)
        for i, dataT in enumerate(eval_loader):
            data, _ = unpack_data_mst(dataT, device=device)
            if total_cond < num_fid_samples:
                save_real_for_fid(data, fid_path, i)
                model.reconstruct_for_fid(data, fid_path, i)
                total_cond += data[0].size(0)
        calculate_inception_features_for_gen_evaluation(args.inception_module_path, device, fid_path)
        fid_randm_list = []
        fid_condgen_list = []
        for modality_target in ['m{}'.format(m) for m in FID_MODALITIES]:
            file_activations_real = os.path.join(fid_path, 'real', modality_target + '_activations.npy')
            if not os.path.exists(file_activations_real):
                continue
            feats_real = np.load(file_activations_real)
            file_activations_randgen = os.path.join(fid_path, 'random',
                                                    modality_target + '_activations.npy')
            if not os.path.exists(file_activations_randgen):
                continue
            feats_randgen = np.load(file_activations_randgen)
            fid_randval = calculate_fid(feats_real, feats_randgen)
            writer.add_scalar("FID/{}/{}".format('random', modality_target), fid_randval, epoch)
            fid_randm_list.append(fid_randval)
            fid_condgen_target_list = []
            for modality_source in ['m{}'.format(m) for m in range(NUM_VAES)]:
                file_activations_gen = os.path.join(fid_path, modality_source,
                                                    modality_target + '_activations.npy')
                if not os.path.exists(file_activations_gen):
                    continue
                feats_gen = np.load(file_activations_gen)
                fid_val = calculate_fid(feats_real, feats_gen)
                writer.add_scalar("FID/{}/{}".format(modality_source, modality_target), fid_val, epoch)
                fid_condgen_target_list.append(fid_val)
            if fid_condgen_target_list:
                fid_condgen_list.append(mean(fid_condgen_target_list))
        if fid_randm_list:
            writer.add_scalar("FID/random_overallavg", mean(fid_randm_list), epoch)
        if fid_condgen_list:
            writer.add_scalar("FID/condionalgeneration_overallavg", mean(fid_condgen_list), epoch)
    if os.path.exists(fid_path):
        shutil.rmtree(fid_path)
        os.makedirs(fid_path)


def train_clf_lr(dl):
    latent_rep = {'m{}'.format(m): {'u': [], 'z': [], 'w': []} for m in range(NUM_VAES)}
    labels_all = []
    for i, dataT_lr in enumerate(dl):
        data, labels_batch = unpack_data_mst(dataT_lr, device=device)
        b_size = data[0].size(0)
        labels_batch = nn.functional.one_hot(labels_batch, num_classes=10).float()
        labels = labels_batch.cpu().data.numpy().reshape(b_size, 10)
        labels_all.append(labels)
        for v, vae in enumerate(model.vaes):
            with torch.no_grad():
                out_z, _qw_x_params_mean, _qw_x_params_lv = vae.enc(data[v])
                _qu_x_params_mean = torch.cat((_qw_x_params_mean, vae.fc_mu_z(out_z)), dim=-1)
                lv_z = vae.fc_lv_z(out_z)
                _qu_x_params_lv = torch.cat((_qw_x_params_lv + Constants.eta,
                                  F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)
                us_v = vae.qu_x(_qu_x_params_mean, _qu_x_params_lv).rsample()
            ws_v, zs_v = torch.split(us_v, [args.latent_dim_w, args.latent_dim_z], dim=-1)
            latent_rep['m{}'.format(v)]['u'].append(us_v.cpu().data.numpy())
            latent_rep['m{}'.format(v)]['z'].append(zs_v.cpu().data.numpy())
            latent_rep['m{}'.format(v)]['w'].append(ws_v.cpu().data.numpy())
    labels_all = np.concatenate(labels_all, axis=0)
    gt = np.argmax(labels_all, axis=1).astype(int)
    clf_lr = dict()
    for v in range(NUM_VAES):
        latent_rep_u = np.concatenate(latent_rep['m{}'.format(v)]['u'], axis=0)
        latent_rep_w = np.concatenate(latent_rep['m{}'.format(v)]['w'], axis=0)
        latent_rep_z = np.concatenate(latent_rep['m{}'.format(v)]['z'], axis=0)
        clf_lr_rep_u = LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000)
        clf_lr_rep_z = LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000)
        clf_lr_rep_w = LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000)
        clf_lr_rep_u.fit(latent_rep_u, gt.ravel())
        clf_lr['m' + str(v) + '_' + 'u'] = clf_lr_rep_u
        clf_lr_rep_w.fit(latent_rep_w, gt.ravel())
        clf_lr['m' + str(v) + '_' + 'w'] = clf_lr_rep_w
        clf_lr_rep_z.fit(latent_rep_z, gt.ravel())
        clf_lr['m' + str(v) + '_' + 'z'] = clf_lr_rep_z
    return clf_lr


if __name__ == '__main__':
    with Timer('MM-VAE') as t:
        agg = defaultdict(list)
        for epoch in range(1, args.epochs + 1):
            train(epoch, agg)
            if epoch % 75 == 0:
                test(epoch, agg)
                save_model_light(model, runPath + '/model_' + str(epoch) + '.rar')
                save_vars(agg, runPath + '/losses_' + str(epoch) + '.rar')
                gen_samples = model.generate()
                for j in range(NUM_VAES):
                    writer.add_image(tag='Generation_m{}'.format(j),
                                     img_tensor=samples_to_tensorboard_grid(j, gen_samples[j], nrow=10),
                                     global_step=epoch)
                if all_clfs_available:
                    cors, means_tgt, mt = cross_coherence()
                    writer.add_scalar("Conditional_coherence_overallavg", mt, global_step=epoch)
                    for i in range(NUM_VAES):
                        writer.add_scalar("Conditional_coherence_avg_target_m{}".format(i), means_tgt[i], global_step=epoch)
                        for j in range(NUM_VAES):
                            writer.add_scalar("Conditional_coherence_m{}xm{}".format(i, j), cors[i][j], global_step=epoch)
                    uncond_coher, _ = unconditional_coherence_and_lr(None)
                    if uncond_coher is not None:
                        writer.add_scalar("Unconditional_coherence", uncond_coher, global_step=epoch)
                else:
                    unconditional_coherence_and_lr(None)
                if args.calc_fid:
                    calculate_fid_routine(fid_path, 10000, epoch)
        writer.flush()
        writer.close()
