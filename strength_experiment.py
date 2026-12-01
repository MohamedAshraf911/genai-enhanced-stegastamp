"""Reproducible strength/JPEG comparison and external-attack evaluation."""

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiment_utils import (IMAGE_EXTENSIONS, apply_strength, load_cover,
                              message_packet, quality_metrics, quantize,
                              recovery_metrics, sha256_file)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def empty_destination(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Refusing to overwrite nonempty destination: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_manifest(images_dir, output, seed=42):
    root = Path(images_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Image directory does not exist: {root}')
    if Path(output).exists():
        raise FileExistsError(f'Manifest already exists: {output}')
    entries, seen = [], set()
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            with Image.open(path) as image:
                image.verify()
            digest = sha256_file(path)
            if digest in seen:
                raise ValueError(f'Duplicate image bytes: {path}; remove duplicates before splitting.')
            seen.add(digest)
            entries.append({'path': path.relative_to(root).as_posix(), 'sha256': digest})
    if len(entries) < 10:
        raise ValueError('Need at least 10 images for a 70/15/15 split; use 500 for the course study.')
    random.Random(seed).shuffle(entries)
    train_end, validation_end = int(len(entries) * .70), int(len(entries) * .85)
    for index, entry in enumerate(entries):
        entry['split'] = ('train' if index < train_end else
                          'validation' if index < validation_end else 'test')
    manifest = {'version': 1, 'seed': seed, 'source_dir': str(root), 'images': entries}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write_json(output, manifest)
    return manifest


def runtime_metadata():
    packages = {}
    for name in ['tensorflow', 'numpy', 'Pillow', 'bchlib', 'scikit-image']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = 'not installed'
    root = Path(__file__).resolve().parent
    code_hashes = {name: sha256_file(root / name) for name in
                   ['strength_experiment.py', 'experiment_utils.py', 'model_io.py',
                    'ecc.py', 'tf_compat.py']}
    return {'python': platform.python_version(), 'packages': packages, 'code_sha256': code_hashes,
            'created_utc': datetime.now(timezone.utc).isoformat()}


def summarize(rows, output):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['strength'], row['condition'])].append(row)
    summary = []
    for (strength, condition), group in groups.items():
        result = {'strength': strength, 'condition': condition, 'n_expected': len(group),
                  'n_decoded': sum(row['status'] == 'ok' for row in group),
                  'message_success_rate': sum(row['message_success'] for row in group) / len(group)}
        for key in ['packet_bit_accuracy', 'payload_bit_accuracy', 'psnr_db', 'ssim']:
            values = [float(row[key]) for row in group if row.get(key) not in [None, '']]
            result[key] = float(np.mean(values)) if values else ''
        summary.append(result)
    write_csv(output / 'summary.csv', summary)
    lines = ['# Experiment summary', '',
             'Strength 1.0 is the baseline. Raw accuracy excludes four fixed padding bits.',
             'Image metrics compare each evaluated image with the fitted original cover.',
             'Missing/invalid outputs count as failed messages; raw metrics use available outputs.',
             'n_expected counts image-message pairs, not independent images.', '',
             '| Strength | Condition | Decoded/expected | Packet bit accuracy | Message recovery | PSNR dB | SSIM |',
             '|---|---|---|---|---|---|---|']
    for row in summary:
        def fmt(key):
            value = row[key]
            return f'{value:.4f}' if value != '' else 'N/A'
        lines.append(f"| {row['strength']} | {row['condition']} | {row['n_decoded']}/{row['n_expected']} | "
                     f"{fmt('packet_bit_accuracy')} | {fmt('message_success_rate')} | "
                     f"{fmt('psnr_db')} | {fmt('ssim')} |")
    (output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('No results to write.')
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(args, model_factory=None, strength_policy=None, extra_conditions=None):
    if model_factory is None:
        from model_io import WatermarkModel
        model_factory = WatermarkModel
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    entries = [entry for entry in manifest['images'] if entry['split'] == args.split]
    if args.limit:
        entries = entries[:args.limit]
    if not entries:
        raise ValueError(f'No images in split {args.split}.')
    source = Path(manifest['source_dir'])
    for entry in entries:
        if sha256_file(source / entry['path']) != entry['sha256']:
            raise ValueError(f"Image has changed since splitting: {entry['path']}")
    packets = [(message, *message_packet(message)) for message in args.messages]
    model_dir = Path(args.model)
    model_hashes = {path.relative_to(model_dir).as_posix(): sha256_file(path)
                    for path in sorted(model_dir.rglob('*')) if path.is_file()}
    rows, attack_inputs, decisions = [], [], []
    with model_factory(args.model) as model:
        output = empty_destination(args.output)
        (output / 'covers').mkdir()
        (output / 'watermarked').mkdir()
        (output / 'jpeg').mkdir()
        if extra_conditions:
            (output / 'distortions').mkdir()
        metadata = {**runtime_metadata(), 'model': str(model_dir.resolve()),
                    'model_sha256': model_hashes, 'manifest': str(Path(args.manifest).resolve()),
                    'manifest_sha256': sha256_file(args.manifest), 'split': args.split,
                    'strengths': args.strengths, 'messages': args.messages,
                    'jpeg_qualities': args.jpeg_qualities, 'selected_images': entries,
                    'preprocessing': 'Pillow ImageOps.fit RGB 400x400, default BICUBIC',
                    'jpeg_settings': {'subsampling': 2, 'optimize': False},
                    'status': 'running'}
        if strength_policy is not None:
            metadata['strength_policy'] = strength_policy.metadata()
            metadata['code_sha256']['adaptive_strength.py'] = sha256_file(
                Path(__file__).resolve().parent / 'adaptive_strength.py')
        if extra_conditions:
            metadata['extra_conditions'] = [name for name, _ in extra_conditions]
        if getattr(args, 'evaluation_protocol', None):
            metadata['evaluation_protocol'] = args.evaluation_protocol
        write_json(output / 'run.json', metadata)
        for image_index, entry in enumerate(entries):
            cover = load_cover(source / entry['path'])
            original = quantize(cover)
            cover_name = f'covers/{image_index:05d}.png'
            Image.fromarray(original).save(output / cover_name)
            for message_index, (message, payload, bits) in enumerate(packets):
                residual = model.encode_residual(cover, bits)
                for strength_index, strength in enumerate(args.strengths):
                    applied_strength = strength
                    if strength == 'adaptive':
                        if strength_policy is None:
                            raise ValueError('Adaptive run requires a strength policy.')
                        decision = strength_policy.select(model, cover, residual, payload, bits)
                        applied_strength = decision['strength']
                        decisions.append({'image': entry['path'], 'message': message, **decision})
                    key = f'i{image_index:05d}_m{message_index:02d}_s{strength_index:02d}'
                    clean_name = f'watermarked/{key}.png'
                    watermarked = quantize(apply_strength(cover, residual, applied_strength))
                    Image.fromarray(watermarked).save(output / clean_name)
                    attack_inputs.append({'id': key, 'image': entry['path'], 'message': message,
                                          'strength': strength, 'applied_strength': applied_strength,
                                          'input': clean_name,
                                          'output_name': key + '.png', 'cover': cover_name})
                    conditions = [('clean', clean_name)]
                    for quality in args.jpeg_qualities:
                        name = f'jpeg/{key}_q{quality}.jpg'
                        Image.fromarray(watermarked).save(output / name, quality=quality,
                                                         subsampling=2, optimize=False)
                        conditions.append((f'jpeg_{quality}', name))
                    for label, transform in extra_conditions or []:
                        name = f'distortions/{key}_{label}.png'
                        distorted = transform(watermarked, entry['path'], message)
                        Image.fromarray(distorted).save(output / name)
                        conditions.append((label, name))
                    for condition, name in conditions:
                        with Image.open(output / name) as image:
                            evaluated = np.asarray(image.convert('RGB'))
                        row = {'image': entry['path'], 'message': message, 'strength': strength,
                               'applied_strength': applied_strength,
                               'condition': condition, 'file': name, 'status': 'ok',
                               **quality_metrics(original, evaluated),
                               **recovery_metrics(payload, bits, model.decode(evaluated))}
                        rows.append(row)
            # Preserve useful progress if a later image/model operation fails.
            write_csv(output / 'results.csv', rows)
            write_json(output / 'attack_inputs.json', attack_inputs)
            if strength_policy is not None:
                write_json(output / 'calibration_decisions.json', decisions)
            print(f'Completed image {image_index + 1}/{len(entries)}', flush=True)
        summarize(rows, output)
        metadata['status'] = 'complete'
        write_json(output / 'run.json', metadata)
    return rows


def evaluate_attacks(args, model_factory=None):
    if model_factory is None:
        from model_io import WatermarkModel
        model_factory = WatermarkModel
    run = Path(args.run)
    metadata = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete':
        raise ValueError('Source experiment is incomplete.')
    model_path = Path(args.model or metadata['model'])
    current_hashes = {p.relative_to(model_path).as_posix(): sha256_file(p)
                      for p in sorted(model_path.rglob('*')) if p.is_file()}
    if current_hashes != metadata['model_sha256']:
        raise ValueError('Use the exact same model as the source experiment.')
    inputs = json.loads((run / 'attack_inputs.json').read_text(encoding='utf-8'))
    rows = []
    with model_factory(model_path) as model:
        output = empty_destination(args.output)
        write_json(output / 'attack.json', {**runtime_metadata(), 'label': args.label,
                   'source_run': str(run.resolve()), 'source_run_sha256': sha256_file(run / 'run.json'),
                   'attacked_dir': str(Path(args.attacked_dir).resolve()),
                   'settings': args.settings, 'status': 'running'})
        for entry in inputs:
            path = Path(args.attacked_dir) / entry['output_name']
            row = {'image': entry['image'], 'message': entry['message'],
                   'strength': entry['strength'], 'condition': args.label,
                   'file': str(path), 'sha256': '', 'status': 'missing', 'psnr_db': '', 'ssim': '',
                   'packet_bit_accuracy': '', 'payload_bit_accuracy': '',
                   'bch_decode_success': 0, 'message_success': 0, 'corrected_bits': -1}
            if path.is_file():
                row['sha256'] = sha256_file(path)
                try:
                    with Image.open(path) as image:
                        # Resize regeneration outputs back to decoder input; no crop.
                        image = image.convert('RGB').resize((400, 400), Image.Resampling.BICUBIC)
                        evaluated = np.asarray(image)
                except OSError:
                    row['status'] = 'invalid_image'
                else:
                    with Image.open(run / entry['cover']) as image:
                        original = np.asarray(image.convert('RGB'))
                    payload, bits = message_packet(entry['message'])
                    row.update(quality_metrics(original, evaluated))
                    row.update(recovery_metrics(payload, bits, model.decode(evaluated)))
                    row['status'] = 'ok'
            rows.append(row)
        write_csv(output / 'results.csv', rows)
        summarize(rows, output)
        record = json.loads((output / 'attack.json').read_text(encoding='utf-8'))
        record.update(status='complete', decoder_resize='RGB BICUBIC to 400x400')
        write_json(output / 'attack.json', record)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Freeze image identities and train/validation/test splits')
    prepare.add_argument('--images-dir', required=True)
    prepare.add_argument('--output', default='experiments/split.json')
    prepare.add_argument('--seed', type=int, default=42)
    run = commands.add_parser('run', help='Compare strength settings on one split')
    run.add_argument('--model', required=True)
    run.add_argument('--manifest', default='experiments/split.json')
    run.add_argument('--split', choices=['pilot', 'validation', 'test', 'holdout', 'reference'], default='validation')
    run.add_argument('--output', required=True)
    run.add_argument('--strengths', nargs='+', type=float, default=[.75, 1., 1.25, 1.5])
    run.add_argument('--messages', nargs='+', default=['Hello', 'Stega42', 'Image12'])
    run.add_argument('--jpeg-qualities', nargs='+', type=int, default=[90, 70, 50])
    run.add_argument('--limit', type=int, help='Use only the first N images of this split for a pilot')
    attack = commands.add_parser('evaluate-attacks', help='Score Student C\'s saved regeneration outputs')
    attack.add_argument('--run', required=True)
    attack.add_argument('--attacked-dir', required=True)
    attack.add_argument('--label', required=True, help='For example diffusion_step60')
    attack.add_argument('--settings', required=True, help='Attack model, seed, resize and other settings')
    attack.add_argument('--output', required=True)
    attack.add_argument('--model', help='Override model location; contents must match original run')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            manifest = prepare_manifest(args.images_dir, args.output, args.seed)
            print(f"Recorded {len(manifest['images'])} images in {args.output}")
        elif args.command == 'run':
            if any(not math.isfinite(s) or s < 0 for s in args.strengths):
                raise ValueError('Strengths must be finite and nonnegative.')
            if 1.0 not in args.strengths or len(set(args.strengths)) != len(args.strengths):
                raise ValueError('Include baseline strength 1.0 and use distinct strengths.')
            if len(set(args.messages)) != len(args.messages):
                raise ValueError('Messages must be distinct.')
            if any(q < 1 or q > 100 for q in args.jpeg_qualities):
                raise ValueError('JPEG quality must be between 1 and 100.')
            if len(set(args.jpeg_qualities)) != len(args.jpeg_qualities):
                raise ValueError('JPEG qualities must be distinct.')
            if args.limit is not None and args.limit <= 0:
                raise ValueError('--limit must be positive.')
            run_experiment(args)
            print(f'Results: {Path(args.output) / "summary.md"}')
        else:
            evaluate_attacks(args)
            print(f'Results: {Path(args.output) / "summary.md"}')
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
