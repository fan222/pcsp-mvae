"""Canonical 2,933-pair protocol shared by CUB model comparisons."""
import csv
import hashlib
from pathlib import Path

TEST_PAIR_COUNT = 2933
FIXED_PAIRS_SHA256 = '753fc8db20e3864b3bd8d99e9c96c276b7da993e6bdc9462ab5a4714de33ee7a'


def validate_fixed_manifest(path):
    """Reject missing, changed, reordered or reduced benchmark manifests."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FIXED_PAIRS_SHA256:
        raise ValueError('CUB requires the unchanged canonical cub_test_fixed_pairs.csv (2,933 pairs)')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != TEST_PAIR_COUNT or [r['index'] for r in rows] != list(map(str, range(TEST_PAIR_COUNT))):
        raise ValueError('Fixed CUB manifest must contain indices 0..2932 in canonical order')
    if len({r['image'] for r in rows}) != TEST_PAIR_COUNT:
        raise ValueError('Fixed CUB manifest must contain 2,933 unique images')
    return digest
