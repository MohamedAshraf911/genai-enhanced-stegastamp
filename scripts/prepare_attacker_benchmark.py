"""Prepare reproducible held-out image-message pairs for attacker evaluation."""

import argparse
import json
import random
import sys
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_utils import load_cover, message_packet, quantize, sha256_file
from model_io import WatermarkModel
from strength_experiment import empty_destination, write_json


def fetch_cover(entry, target):
    if target.is_file() and sha256_file(target) == entry['sha256']:
        return
    url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{entry['path']}"
    response = requests.get(url, timeout=(30, 120))
    response.raise_for_status()
    target.write_bytes(response.content)
    if sha256_file(target) != entry['sha256']:
        target.unlink()
        raise ValueError(f"Downloaded cover checksum mismatch: {entry['path']}")
    with Image.open(target) as image:
        image.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='reproducibility/decoder_v4/training_split_v3.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--covers', type=int, default=20)
    parser.add_argument('--messages-per-cover', type=int, default=3)
    parser.add_argument('--seed', type=int, default=4162026)
    parser.add_argument('--model', default='saved_models/community_ytfrdfiw')
    args = parser.parse_args()

    source_manifest = json.loads((ROOT / args.manifest).read_text(encoding='utf-8'))
    holdout = [entry for entry in source_manifest['images'] if entry['split'] == 'holdout']
    if len(holdout) < args.covers:
        raise ValueError('Not enough held-out covers in the source manifest.')
    rng = random.Random(args.seed)
    selected = rng.sample(sorted(holdout, key=lambda row: row['path']), args.covers)
    output = empty_destination(ROOT / args.output)
    (output / 'covers').mkdir()
    (output / 'clean').mkdir()
    (output / 'jpeg70').mkdir()

    records, used_messages = [], set()
    with WatermarkModel(ROOT / args.model) as model:
        for cover_index, entry in enumerate(selected):
            cover_path = output / 'covers' / entry['path']
            fetch_cover(entry, cover_path)
            cover = load_cover(cover_path)
            for message_index in range(args.messages_per_cover):
                while True:
                    message = ''.join(rng.choices(
                        '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz', k=7))
                    if message not in used_messages:
                        used_messages.add(message)
                        break
                payload, bits = message_packet(message)
                watermarked = quantize(cover + model.encode_residual(cover, bits))
                identifier = f"{Path(entry['path']).stem}_{message_index}"
                clean = f'clean/{identifier}.png'
                jpeg = f'jpeg70/{identifier}.jpg'
                Image.fromarray(watermarked).save(output / clean)
                Image.fromarray(watermarked).save(output / jpeg, quality=70, optimize=False)
                records.append({
                    'id': identifier,
                    'cover': entry['path'],
                    'cover_sha256': entry['sha256'],
                    'message': message,
                    'payload_hex': payload.hex(),
                    'bits': bits.tolist(),
                    'clean': clean,
                    'clean_sha256': sha256_file(output / clean),
                    'jpeg70': jpeg,
                    'jpeg70_sha256': sha256_file(output / jpeg),
                    'diffusion_output': f'{identifier}.png',
                })
            print(f'Prepared cover {cover_index + 1}/{len(selected)}', flush=True)

    write_json(output / 'benchmark.json', {
        'version': 1,
        'seed': args.seed,
        'source_manifest': str((ROOT / args.manifest).resolve()),
        'source_manifest_sha256': sha256_file(ROOT / args.manifest),
        'embedding_model': str((ROOT / args.model).resolve()),
        'embedding_strength': 1.0,
        'covers': len(selected),
        'messages_per_cover': args.messages_per_cover,
        'cases': records,
    })
    print(f'Prepared {len(records)} cases at {output}', flush=True)


if __name__ == '__main__':
    main()
