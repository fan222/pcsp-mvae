"""Calibration and diagnostics; do not change generation or select samples."""
from collections import Counter
import re

import numpy as np


def text_diagnostics(captions):
    words = [re.findall(r'[a-z]+', caption.lower()) for caption in captions]
    counts = Counter(word for sentence in words for word in sentence)
    return {
        'n': len(captions), 'unique_captions': len(set(captions)),
        'empty_captions': sum(not caption.strip() for caption in captions),
        'vocabulary_words': len(counts),
        'mean_words': float(np.mean([len(sentence) for sentence in words])),
        'adjacent_repeat_percent': float(100*np.mean([
            any(a == b for a, b in zip(sentence, sentence[1:])) for sentence in words])),
        'repeated_trigram_percent': float(100*np.mean([
            len(set(zip(sentence, sentence[1:], sentence[2:]))) < max(0, len(sentence)-2)
            for sentence in words])),
        'top_words': [list(item) for item in counts.most_common(20)],
        'definition': 'lowercase English words; punctuation ignored; repetition is percent of captions',
    }


def random_retrieval_reference(n, labels):
    result = {'instance': {f'R@{k}': 100*k/n for k in (1, 5, 10)}}
    if labels is not None:
        counts = Counter(labels)
        sizes = np.asarray([counts[label] for label in labels], dtype=float)
        result['class'] = {}
        for k in (1, 5, 10):
            miss = np.ones(n)
            for i in range(k):
                miss *= np.maximum(n-sizes-i, 0)/(n-i)
            result['class'][f'R@{k}'] = float(100*np.mean(1-miss))
    return result


def similarity_controls(similarity, labels, seed=2026, permutations=1000):
    """Exact off-diagonal controls on the SAME image/text marginals.

    Row bootstrap fixes the candidate gallery; it is not training-seed uncertainty.
    A random bijective permutation may retain fixed points; exact wrong-pair means
    exclude the diagonal. All RNG is local and leaves training RNG untouched.
    """
    if permutations < 2:
        raise ValueError('At least two permutations are required')
    scores = np.asarray(similarity, dtype=np.float64)*100
    n = len(scores)
    diag = scores.diagonal().copy()
    wrong = (scores.sum(1)-diag)/(n-1)
    gain = diag-wrong
    rng = np.random.default_rng(seed)
    null = np.asarray([scores[np.arange(n), rng.permutation(n)].mean()
                       for _ in range(permutations)])
    boot = np.asarray([gain[rng.integers(n, size=n)].mean() for _ in range(permutations)])
    result = {
        'matched_mean': float(diag.mean()),
        'all_wrong_mean': float(wrong.mean()), 'pairing_gain': float(gain.mean()),
        'pairing_gain_row_bootstrap_low': float(np.quantile(boot, .025)),
        'pairing_gain_row_bootstrap_high': float(np.quantile(boot, .975)),
        'permutation_mean': float(null.mean()),
        'permutation_std': float(null.std(ddof=1)),
        'permutation_p_upper': float((1+np.sum(null >= diag.mean()))/(permutations+1)),
        'permutations': permutations, 'seed': seed,
        'unit': 'CLIP cosine x100; not percent',
        'definition': 'paired mean minus mean of ALL off-diagonal pairs on the same generated/real set',
        'uncertainty': '95% row bootstrap with fixed gallery; not training-seed uncertainty',
        'permutation_definition': 'uniform random bijections; fixed points allowed; one-sided randomization test',
    }
    if labels is not None:
        labels = np.asarray(labels)
        same = labels[:, None] == labels[None, :]
        np.fill_diagonal(same, False)
        counts = same.sum(1)
        valid = counts > 0
        result['same_class_query_count'] = int(valid.sum())
        if valid.any():
            within = np.sum(scores*same, axis=1)[valid]/counts[valid]
            result['same_class_wrong_mean'] = float(within.mean())
            result['within_class_pairing_gain'] = float((diag[valid]-within).mean())
        cross = labels[:, None] != labels[None, :]
        counts = cross.sum(1)
        valid = counts > 0
        result['cross_class_query_count'] = int(valid.sum())
        if valid.any():
            result['cross_class_wrong_mean'] = float(
                (np.sum(scores*cross, axis=1)[valid]/counts[valid]).mean())
        result['class_control_definition'] = 'mean over eligible queries of all same-/cross-species wrong candidates; not one shuffle'
    return result


def rank_diagnostics(scores, order, ranks):
    counts = np.bincount(order[:, 0], minlength=len(order))
    return {
        'median_rank': float(np.median(ranks)), 'mean_rank': float(ranks.mean()),
        'unique_top1_candidates': int(np.sum(counts > 0)),
        'largest_top1_hub_count': int(counts.max()),
        'top10_hubs_share_percent': float(100*np.sort(counts)[-10:].sum()/len(order)),
        'paired_score_tie_query_percent': float(100*np.mean(
            np.sum(scores == scores.diagonal()[:, None], axis=1) > 1)),
    }
