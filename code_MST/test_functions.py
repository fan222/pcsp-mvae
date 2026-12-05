import os
import numpy as np
import glob
from fid.inception import InceptionV3
from fid.fid_score import get_activations
from fid.fid_score import calculate_frechet_distance
from sklearn.metrics import accuracy_score

NUM_MODALITIES = 3  # MNIST, SVHN, Text
FID_MODALITIES = [0, 1]  # Only image targets (MNIST=0, SVHN=1) are evaluated with Inception FID.

def calculate_inception_features_for_gen_evaluation(inception_state_dict_path, device,
                                                     dir_fid_base, dims=2048, batch_size=128):
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx], path_state_dict=inception_state_dict_path)
    model = model.to(device)

    # Calculate real activations from real images saved by the current MST test loader.
    for modality_num in FID_MODALITIES:
        modality = 'm{}'.format(modality_num)
        filename_act_real_calc = os.path.join(dir_fid_base, 'real', modality + '_activations.npy')
        if os.path.exists(filename_act_real_calc):
            continue
        files_real_calc = glob.glob(os.path.join(dir_fid_base, 'real', modality, '*.png'))
        if len(files_real_calc) == 0:
            raise RuntimeError('No real images found for FID modality {} in {}'.format(
                modality, os.path.join(dir_fid_base, 'real', modality)))
        act_real_calc = get_activations(files_real_calc, model, device, batch_size, dims, verbose=False)
        np.save(filename_act_real_calc, act_real_calc)

    # Calculate generated activations for image targets only. Text can still be a conditioning source.
    prefixes = ['random'] + ['m{}'.format(m) for m in range(NUM_MODALITIES)]
    for prefix in prefixes:
        dir_gen = os.path.join(dir_fid_base, prefix)
        if not os.path.exists(dir_gen):
            continue
        for modality in ['m{}'.format(m) for m in FID_MODALITIES]:
            files_gen = glob.glob(os.path.join(dir_gen, modality, '*' + '.png'))
            if len(files_gen) == 0:
                continue
            filename_act = os.path.join(dir_gen, modality + '_activations.npy')
            act_rand_gen = get_activations(files_gen, model, device, batch_size, dims, verbose=False)
            np.save(filename_act, act_rand_gen)


def calculate_fid(feats_real, feats_gen):
    mu_real = np.mean(feats_real, axis=0)
    sigma_real = np.cov(feats_real, rowvar=False)
    mu_gen = np.mean(feats_gen, axis=0)
    sigma_gen = np.cov(feats_gen, rowvar=False)
    fid = calculate_frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)
    return fid


def classify_latent_representations(clf_lr, data, labels):
    gt = np.argmax(labels, axis=1).astype(int)
    accuracies = dict()
    for k, data_k in enumerate(data):
        data_rep_u, data_rep_w, data_rep_z = data_k

        clf_key_u = 'm' + str(k) + '_' + 'u'
        clf_lr_rep_u = clf_lr[clf_key_u]
        y_pred_rep_u = clf_lr_rep_u.predict(data_rep_u)
        accuracy_rep_u = accuracy_score(gt, y_pred_rep_u.ravel())
        accuracies[clf_key_u] = accuracy_rep_u

        clf_key_z = 'm' + str(k) + '_' + 'z'
        clf_lr_rep_z = clf_lr[clf_key_z]
        y_pred_rep_z = clf_lr_rep_z.predict(data_rep_z)
        accuracy_rep_z = accuracy_score(gt, y_pred_rep_z.ravel())
        accuracies[clf_key_z] = accuracy_rep_z

        clf_key_w = 'm' + str(k) + '_' + 'w'
        clf_lr_rep_w = clf_lr[clf_key_w]
        y_pred_rep_w = clf_lr_rep_w.predict(data_rep_w)
        accuracy_rep_w = accuracy_score(gt, y_pred_rep_w.ravel())
        accuracies[clf_key_w] = accuracy_rep_w
    return accuracies
