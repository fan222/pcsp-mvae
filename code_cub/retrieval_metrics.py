"""Exact full-gallery paired and same-class hit rates; scores are query x candidate."""

import numpy as np


def retrieval_metrics(similarity, class_labels, ks=(1, 5, 10)):
    scores = np.asarray(similarity)
    labels = np.asarray(class_labels)
    n = len(labels)
    if n == 0 or scores.shape != (n, n) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite NxN matrix and N class labels")
    if not ks or any(k < 1 or k > n for k in ks):
        raise ValueError("Every recall K must lie between 1 and gallery size")
    result, details = {}, {}
    for direction, matrix in [("image_to_text", scores), ("text_to_image", scores.T)]:
        # Stable sorting fixes exact ties by original candidate index, never by target ID.
        order = np.argsort(-matrix, axis=1, kind="stable")
        instance_rank = np.argmax(order == np.arange(n)[:, None], axis=1) + 1
        same_class = labels[order] == labels[:, None]
        class_rank = np.argmax(same_class, axis=1) + 1
        result[direction] = {
            "instance": {f"R@{k}": float(100 * np.mean(instance_rank <= k)) for k in ks},
            "class": {f"R@{k}": float(100 * np.mean(class_rank <= k)) for k in ks},
        }
        details[direction] = {
            "instance_rank": instance_rank,
            "class_rank": class_rank,
            "top_indices": order[:, :max(ks)],
        }
    return result, details


def random_retrieval_reference(class_labels, ks=(1, 5, 10)):
    """Expected micro recall of a uniformly random candidate permutation."""
    labels = np.asarray(class_labels)
    n = len(labels)
    counts = np.unique(labels, return_counts=True)[1]
    result = {"instance": {}, "class": {}}
    for k in ks:
        result["instance"][f"R@{k}"] = 100.0 * k / n
        expected = 0.0
        for count in counts:
            miss = 1.0
            for position in range(k):
                miss *= max(n - int(count) - position, 0) / (n - position)
            expected += int(count) * (1 - miss) / n
        result["class"][f"R@{k}"] = 100.0 * expected
    return result
