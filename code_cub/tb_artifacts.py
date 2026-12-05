"""Small, portable TensorBoard reports plus lossless text/rank archives.

Full generated image sets and neural features are intentionally NOT embedded.
Use --eval-artifacts full if future feature/image-level recomputation is needed.
"""
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ARCHIVE_TAG = 'Artifacts/evaluation_gzip_base64'
ARCHIVE_FORMAT = 'cub-evaluation-text-v1'


def pack_text_files(files):
    raw = json.dumps({'format': ARCHIVE_FORMAT, 'files': files},
                     ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    compressed = gzip.compress(raw, mtime=0)
    return json.dumps({'format': ARCHIVE_FORMAT, 'sha256': hashlib.sha256(compressed).hexdigest(),
                       'data': base64.b64encode(compressed).decode('ascii')}, separators=(',', ':'))


def unpack_text_files(payload):
    envelope = json.loads(payload)
    if envelope.get('format') != ARCHIVE_FORMAT:
        raise ValueError('Unknown CUB TensorBoard archive format')
    compressed = base64.b64decode(envelope['data'], validate=True)
    if hashlib.sha256(compressed).hexdigest() != envelope['sha256']:
        raise ValueError('TensorBoard archive checksum mismatch')
    archive = json.loads(gzip.decompress(compressed))
    if archive.get('format') != ARCHIVE_FORMAT or not isinstance(archive.get('files'), dict):
        raise ValueError('Invalid CUB TensorBoard archive')
    return archive['files']


def log_scalars(writer, prefix, value, step):
    if isinstance(value, dict):
        for key, item in value.items():
            log_scalars(writer, f'{prefix}/{key}', item, step)
    elif isinstance(value, (int, float)):
        if not np.isfinite(value):
            raise ValueError(f'Non-finite TensorBoard scalar: {prefix}')
        writer.add_scalar(prefix, value, step)


def read_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def read_text_exact(path):
    # Preserve CRLF too: the canonical CSV's byte hash is part of the protocol.
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return stream.read()


def log_report(writer, summary, directory, step, *, reference=False, sample_count=12):
    """Log metrics, distributions, fixed-random examples and every caption/rank.

    directory contains temporary or retained CSV/PNG files. No feature arrays are
    required to export the lossless text bundle from TensorBoard later.
    """
    directory = Path(directory)
    prefix = 'Reference' if reference else 'Evaluation'
    writer.add_text(f'{prefix}/summary_json', json.dumps(summary, ensure_ascii=False, indent=2), step)
    if reference:
        tasks = [('real_real', summary['real_real'])]
    else:
        tasks = [(name, summary[name]) for name in ('text_to_image', 'image_to_text', 'unconditional')]
        for key in ('c_KID', 'uc_KID'):
            writer.add_scalar(f'Evaluation/{key}', summary[key]['mean'], step)
            writer.add_scalar(f'Evaluation/{key}_subset_std', summary[key]['subset_std'], step)
            writer.add_scalar(f'Main/{key}', summary[key]['mean'], step)
    for name, metrics in tasks:
        log_scalars(writer, f'{prefix}/{name}', metrics, step)
        if not reference:
            writer.add_scalar(f'Main/{name}/CLIP_similarity', metrics['mean_similarity'], step)
            if name != 'unconditional':
                writer.add_scalar(f'Main/{name}/class_mR@10',
                                  metrics['bidirectional_mean_percent']['class']['R@10'], step)
        ranks = read_rows(directory/f'{name}_ranks.csv')
        for direction in ('image_to_text', 'text_to_image'):
            subset = [row for row in ranks if row['direction'] == direction]
            for column in ('instance_rank', 'class_rank', 'paired_similarity_x100'):
                values = np.asarray([float(row[column]) for row in subset if row[column] != ''])
                if values.size:
                    writer.add_histogram(f'{prefix}/{name}/distributions/{direction}/{column}', values, step)
    files = {path.name: read_text_exact(path)
             for path in directory.iterdir() if path.suffix == '.csv' and path.is_file()}
    files['summary.json'] = json.dumps(summary, ensure_ascii=False, indent=2)+'\n'
    writer.add_text(ARCHIVE_TAG, pack_text_files(files), step)
    writer.add_text(f'{prefix}/artifact_policy',
                    'All summary JSON, captions, fixed manifest and actual ranks are losslessly archived in '
                    'Artifacts/evaluation_gzip_base64. Export with export_tb_results.py. '
                    'Only fixed-random image previews are in TB; full PNG/features require --eval-artifacts full. '
                    'Main has seven headline values; complete R@1/5/10 remains under Evaluation.', step)
    if reference:
        writer.flush()
        return
    n = summary['protocol']['n']
    seed = summary['protocol']['eval_seed']
    indices = np.sort(np.random.default_rng(seed).choice(n, size=min(sample_count, n), replace=False))
    pair_rows = {name: read_rows(directory/f'{name}_pairs.csv') for name, _ in tasks}
    # Manifest paths are always relative to the workspace's evaluation root.
    for name in ('text_to_image', 'image_to_text', 'unconditional'):
        images = []
        for index in indices:
            with Image.open(directory.parent/pair_rows[name][index]['image']) as image:
                images.append(np.asarray(image.convert('RGB')))
        writer.add_images(f'Samples/{name}/fixed_random_images', np.stack(images), step, dataformats='NHWC')
    text = ['| index | condition species | fixed human caption | image-to-text output | unconditional output |',
            '|---|---|---|---|---|']
    def escape(value):
        return value.replace('|', '\\|').replace('\n', ' ')
    for index in indices:
        image_row = pair_rows['image_to_text'][index]
        text.append('| '+' | '.join(escape(str(value)) for value in (
            index, image_row['class_name'], pair_rows['text_to_image'][index]['caption'],
            image_row['caption'], pair_rows['unconditional'][index]['caption']))+' |')
    writer.add_text('Samples/fixed_random_captions', '\n'.join(text), step)
    writer.add_text('Samples/protocol', json.dumps({
        'indices': indices.tolist(), 'seed': seed,
        'selection': 'fixed random indices, independent of scores; same across epochs/models',
        'image_to_text_images': 'real 64x64 inputs',
        'unconditional': 'not conditioned on corresponding real image/caption; indices only identify joint samples',
    }, indent=2), step)
    writer.flush()


def export_archives(logdir, output, overwrite=False):
    """Recover JSON/CSVs from ONLY event files, without dataset or model weights."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(logdir), size_guidance={'tensors': 0}).Reload()
    tag = ARCHIVE_TAG+'/text_summary'
    if tag not in events.Tags()['tensors']:
        raise ValueError('No CUB v2 archive found; old runs need backfill_tensorboard.py first')
    root = Path(output).resolve()
    exported = []
    for event in events.Tensors(tag):
        files = unpack_text_files(event.tensor_proto.string_val[0].decode('utf-8'))
        target = root/('reference' if event.step == 0 else f'epoch_{event.step:04d}')
        for name, value in files.items():
            # Archives are data, never filesystem instructions. Only simple filenames.
            if (not isinstance(name, str) or '/' in name or '\\' in name or ':' in name
                    or Path(name).name != name or name in ('.', '..')
                    or Path(name).suffix not in ('.json', '.csv') or not isinstance(value, str)):
                raise ValueError(f'Unsafe archive member: {name!r}')
            destination = target/name
            destination.resolve().relative_to(root)
            target.mkdir(parents=True, exist_ok=True)
            if destination.exists() and not overwrite:
                raise FileExistsError(f'{destination} exists; use --overwrite explicitly')
            destination.write_text(value, encoding='utf-8', newline='')
        exported.append(str(target))
    return exported
