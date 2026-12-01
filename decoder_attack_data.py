"""Checksummed cached examples shared by decoder adaptation and evaluation."""
import json
import io
from pathlib import Path

import numpy as np
from PIL import Image

from experiment_utils import recovery_metrics, sha256_file

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_config():
    return read_json(ROOT / 'configs/decoder_attack_v4.json')


def run_root():
    return ROOT / load_config()['output']


def decoder_pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB').resize((400, 400), Image.Resampling.BICUBIC))


def examples(split, pilot=False):
    config = load_config()
    records = read_json(run_root() / 'examples.json')['examples']
    records = [r for r in records if r['split'] == split]
    if pilot:
        covers = sorted({r['cover'] for r in records})[:config['pilot_covers'][split]]
        records = [r for r in records if r['cover'] in covers]
    return records


def attack_path(record, quality):
    return run_root() / 'attacks' / f'q{quality}' / (record['id'] + '.png')


def verify_clean(record):
    path = run_root() / record['clean']
    if sha256_file(path) != record['clean_sha256']:
        raise ValueError('Cached encoded image checksum mismatch: ' + record['id'])
    return path


def verify_attacks(records, quality, split):
    """Require a completed generation manifest, not just loosely named PNGs."""
    metadata = read_json(run_root() / 'attacks' / f'q{quality}' / f'{split}_full.json')
    indexed = {entry['id']: entry for entry in metadata['outputs']}
    for record in records:
        entry = indexed[record['id']]
        path = attack_path(record, quality)
        if path.relative_to(run_root()).as_posix() != entry['path'] or sha256_file(path) != entry['sha256']:
            raise ValueError('Cached attack checksum mismatch: ' + record['id'])
    return metadata


def score(model, records, quality, include_controls=False):
    rows = []
    for record in records:
        payload = bytes.fromhex(record['payload_hex'])
        bits = np.array(record['bits'], dtype=np.uint8)
        clean = decoder_pixels(verify_clean(record))
        conditions = [('clean', clean), (f'q{quality}', decoder_pixels(attack_path(record, quality)))]
        if include_controls:
            # Upstream VAE attack resizes 400 -> 512; isolate that geometry effect.
            resized = Image.fromarray(clean).resize((512, 512), Image.Resampling.BICUBIC)
            conditions.append(('resize_only', np.asarray(resized.resize((400, 400), Image.Resampling.BICUBIC))))
            buffer = io.BytesIO()
            Image.fromarray(clean).save(buffer, format='JPEG', quality=70)
            buffer.seek(0)
            with Image.open(buffer) as image:
                conditions.append(('jpeg70', np.asarray(image.convert('RGB'))))
        for condition, pixels in conditions:
            rows.append({'id': record['id'], 'cover': record['cover'], 'split': record['split'],
                         'condition': condition,
                         **recovery_metrics(payload, bits, model.decode(pixels))})
    summary = {}
    for condition in sorted({r['condition'] for r in rows}):
        group = [r for r in rows if r['condition'] == condition]
        summary[condition] = {'count': len(group),
            'message_success': sum(r['message_success'] for r in group),
            'packet_bit_accuracy': float(np.mean([r['packet_bit_accuracy'] for r in group])),
            'packet_bit_errors': int(round(sum((1-r['packet_bit_accuracy'])*96 for r in group)))}
    return rows, summary
