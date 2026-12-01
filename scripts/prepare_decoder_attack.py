"""Prepare fixed-encoder examples with varied BCH-protected messages."""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import load_config, read_json, run_root
from experiment_utils import load_cover, message_packet, quantize, sha256_file
from model_io import WatermarkModel
from strength_experiment import empty_destination, write_json


def main():
    config = load_config()
    output = empty_destination(run_root())
    (output / 'clean').mkdir()
    manifest = read_json(ROOT / config['source_manifest'])
    source = Path(manifest['source_dir'])
    rng = random.Random(config['seed'])
    chosen = []
    for split, count in config['covers'].items():
        pool = sorted([r for r in manifest['images'] if r['split'] == split], key=lambda r: r['path'])
        chosen += [{**r, 'split': split} for r in rng.sample(pool, count)]
    if len({r['sha256'] for r in chosen}) != len(chosen):
        raise ValueError('Cover leakage across v4 splits.')
    records = []
    used_messages = set()
    with WatermarkModel(ROOT / config['source_model']) as model:
        for i, entry in enumerate(chosen):
            path = source / entry['path']
            if sha256_file(path) != entry['sha256']:
                raise ValueError('Source cover checksum mismatch.')
            cover = load_cover(path)
            for j in range(config['messages_per_cover']):
                message = ''.join(rng.choices('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz', k=7))
                while message in used_messages:
                    message = ''.join(rng.choices('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz', k=7))
                used_messages.add(message)
                payload, bits = message_packet(message)
                pixels = quantize(cover + model.encode_residual(cover, bits))
                identifier = f"{entry['split']}_{Path(entry['path']).stem}_{j}"
                relative = f'clean/{identifier}.png'
                Image.fromarray(pixels).save(output / relative)
                records.append({'id': identifier, 'cover': entry['path'], 'cover_sha256': entry['sha256'],
                    'split': entry['split'], 'clean': relative, 'clean_sha256': sha256_file(output / relative),
                    'payload_hex': payload.hex(), 'bits': bits.tolist()})
            if (i+1) % 10 == 0:
                print(f'Encoded {i+1}/{len(chosen)} covers', flush=True)
    write_json(output / 'examples.json', {'config': config,
        'source_manifest_sha256': sha256_file(ROOT / config['source_manifest']),
        'source_model_files': {p.relative_to(ROOT / config['source_model']).as_posix(): sha256_file(p)
                               for p in (ROOT / config['source_model']).rglob('*') if p.is_file()},
        'examples': records})
    print(f'Prepared {len(records)} unique messages on {len(chosen)} covers', flush=True)


if __name__ == '__main__':
    main()
