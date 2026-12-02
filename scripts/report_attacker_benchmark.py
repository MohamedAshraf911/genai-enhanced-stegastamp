"""Score paired attacker outputs with cover-clustered bootstrap intervals."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decoder_attack_data import decoder_pixels
from experiment_utils import load_cover, quality_metrics, quantize, recovery_metrics, sha256_file
from model_io import WatermarkModel
from strength_experiment import empty_destination, write_json


def cluster_bootstrap(rows, key, repetitions=5000, seed=2026):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['cover']].append(row[key])
    values = np.array([group for group in grouped.values()], dtype=object)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repetitions):
        indices = rng.integers(0, len(values), size=len(values))
        sample = [item for index in indices for item in values[index]]
        estimates.append(float(np.mean(sample)))
    return {
        'estimate': float(np.mean([row[key] for row in rows])),
        'ci95_low': float(np.quantile(estimates, .025)),
        'ci95_high': float(np.quantile(estimates, .975)),
        'clusters': len(grouped),
        'bootstrap_repetitions': repetitions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--attack', action='append', default=[],
                        help='LABEL=DIRECTORY for an externally generated condition')
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--allow-partial-attacks', action='store_true')
    args = parser.parse_args()

    experiment = (ROOT / args.experiment).resolve()
    benchmark = json.loads((experiment / 'benchmark.json').read_text(encoding='utf-8'))
    conditions = {'clean': None, 'jpeg70': 'jpeg70'}
    for value in args.attack:
        label, directory = value.split('=', 1)
        conditions[label] = (ROOT / directory).resolve()
    output = empty_destination(ROOT / args.output)
    models = {
        'Original': ROOT / benchmark['embedding_model'],
        'Improved v4': ROOT / 'models/decoder_v4_attack_adapted',
    }
    rows = []
    visibility = []
    for model_name, model_path in models.items():
        with WatermarkModel(model_path) as model:
            for record in benchmark['cases']:
                payload = bytes.fromhex(record['payload_hex'])
                expected = np.asarray(record['bits'], dtype=np.uint8)
                clean_path = experiment / record['clean']
                if sha256_file(clean_path) != record['clean_sha256']:
                    raise ValueError(f"Clean image checksum mismatch: {record['id']}")
                clean_pixels = decoder_pixels(clean_path)
                if model_name == 'Original':
                    original_pixels = quantize(load_cover(experiment / 'covers' / record['cover']))
                    visibility.append(quality_metrics(original_pixels, clean_pixels))
                for condition, directory in conditions.items():
                    if condition == 'clean':
                        path = clean_path
                    elif condition == 'jpeg70':
                        path = experiment / record['jpeg70']
                        if sha256_file(path) != record['jpeg70_sha256']:
                            raise ValueError(f"JPEG image checksum mismatch: {record['id']}")
                    else:
                        path = Path(directory) / f"{record['id']}_{condition}.png"
                        if not path.is_file():
                            alternative = Path(directory) / f"{record['id']}_{condition.removeprefix('diffusion_')}.png"
                            path = alternative if alternative.is_file() else path
                        if not path.is_file() and args.allow_partial_attacks:
                            continue
                        if not path.is_file():
                            raise FileNotFoundError(f'Missing attacked output for {record["id"]}: {path}')
                    pixels = decoder_pixels(path)
                    metrics = recovery_metrics(payload, expected, model.decode(pixels))
                    quality = quality_metrics(clean_pixels, pixels)
                    rows.append({
                        'model': model_name, 'condition': condition, 'cover': record['cover'],
                        'id': record['id'], 'message': record['message'],
                        'packet_bit_accuracy': metrics['packet_bit_accuracy'],
                        'correct_bits': round(96 * metrics['packet_bit_accuracy']),
                        'message_success': bool(metrics['message_success']),
                        'psnr_db': quality['psnr_db'] if np.isfinite(quality['psnr_db']) else None,
                        'ssim': quality['ssim'],
                    })
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for model_name in models:
        summary[model_name] = {}
        for condition in conditions:
            selected = [row for row in rows
                        if row['model'] == model_name and row['condition'] == condition]
            summary[model_name][condition] = {
                'count': len(selected),
                'packet_bit_accuracy': cluster_bootstrap(
                    selected, 'packet_bit_accuracy', args.bootstrap),
                'message_recovery': cluster_bootstrap(
                    selected, 'message_success', args.bootstrap),
                'correct_bits': sum(row['correct_bits'] for row in selected),
                'total_bits': 96 * len(selected),
                'mean_psnr_db': (float(np.mean([row['psnr_db'] for row in selected
                                               if row['psnr_db'] is not None]))
                                 if any(row['psnr_db'] is not None for row in selected)
                                 else None),
                'mean_ssim': float(np.mean([row['ssim'] for row in selected])),
            }
    paired = {}
    for condition in conditions:
        original = {(row['cover'], row['id']): row for row in rows
                    if row['model'] == 'Original' and row['condition'] == condition}
        improved = {(row['cover'], row['id']): row for row in rows
                    if row['model'] == 'Improved v4' and row['condition'] == condition}
        deltas = [
            {'cover': cover, 'id': identifier,
             'packet_bit_accuracy': improved[(cover, identifier)]['packet_bit_accuracy']
                                    - original[(cover, identifier)]['packet_bit_accuracy'],
             'message_success': int(improved[(cover, identifier)]['message_success'])
                                - int(original[(cover, identifier)]['message_success'])}
            for cover, identifier in sorted(original.keys() & improved.keys())
        ]
        paired[condition] = {
            'packet_bit_accuracy_gain': cluster_bootstrap(
                deltas, 'packet_bit_accuracy', args.bootstrap),
            'message_recovery_gain': cluster_bootstrap(
                deltas, 'message_success', args.bootstrap),
        }
    visibility_summary = {
        'reference': 'cover preprocessed to 400x400 RGB',
        'candidate': 'clean fixed-encoder watermarked PNG',
        'count': len(visibility),
        'mean_psnr_db': float(np.mean([value['psnr_db'] for value in visibility])),
        'mean_ssim': float(np.mean([value['ssim'] for value in visibility])),
    }
    write_json(output / 'summary.json', {
        'experiment': str(experiment.relative_to(ROOT)),
        'conditions': list(conditions),
        'models': {name: str(path.relative_to(ROOT)) for name, path in models.items()},
        'bootstrap': {'method': 'cover-clustered percentile', 'repetitions': args.bootstrap, 'seed': 2026},
        'summary': summary,
        'paired_gain_v4_minus_original': paired,
        'watermark_visibility': visibility_summary,
    })

    lines = ['# Attacker benchmark', '',
             'Confidence intervals are cover-clustered 95% percentile bootstrap intervals.', '',
             '| Condition | Decoder | Correct bits | Packet accuracy | Exact messages | Mean PSNR | Mean SSIM |',
             '|---|---|---:|---|---|---:|---:|']
    for condition in conditions:
        for model_name in models:
            value = summary[model_name][condition]
            bit = value['packet_bit_accuracy']
            message = value['message_recovery']
            lines.append(
                f"| {condition} | {model_name} | {value['correct_bits']}/{value['total_bits']} | "
                f"{100*bit['estimate']:.3f}% [{100*bit['ci95_low']:.3f}, {100*bit['ci95_high']:.3f}] | "
                f"{100*message['estimate']:.1f}% [{100*message['ci95_low']:.1f}, {100*message['ci95_high']:.1f}] | "
                f"{value['mean_psnr_db']:.2f} | {value['mean_ssim']:.3f} |"
                if value['mean_psnr_db'] is not None else
                f"| {condition} | {model_name} | {value['correct_bits']}/{value['total_bits']} | "
                f"{100*bit['estimate']:.3f}% [{100*bit['ci95_low']:.3f}, {100*bit['ci95_high']:.3f}] | "
                f"{100*message['estimate']:.1f}% [{100*message['ci95_low']:.1f}, {100*message['ci95_high']:.1f}] | "
                f"Identical | {value['mean_ssim']:.3f} |")
    lines += ['', '## Paired v4 gain over original', '',
              '| Condition | Raw-accuracy gain | Exact-message gain |',
              '|---|---:|---:|']
    for condition in conditions:
        bit = paired[condition]['packet_bit_accuracy_gain']
        message = paired[condition]['message_recovery_gain']
        lines.append(
            f"| {condition} | {100*bit['estimate']:+.3f} pp "
            f"[{100*bit['ci95_low']:+.3f}, {100*bit['ci95_high']:+.3f}] | "
            f"{100*message['estimate']:+.1f} pp "
            f"[{100*message['ci95_low']:+.1f}, {100*message['ci95_high']:+.1f}] |")
    lines += ['', '## Watermark visibility', '',
              f"Clean watermarked PNG versus the preprocessed cover: "
              f"{visibility_summary['mean_psnr_db']:.2f} dB PSNR and "
              f"{visibility_summary['mean_ssim']:.3f} SSIM across "
              f"{visibility_summary['count']} cases."]
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.arange(len(conditions))
    width = .34
    fig, axis = plt.subplots(figsize=(max(8, len(conditions) * 1.6), 5))
    for index, model_name in enumerate(models):
        values = [100 * summary[model_name][condition]['packet_bit_accuracy']['estimate']
                  for condition in conditions]
        errors_low = [values[i] - 100 * summary[model_name][condition]['packet_bit_accuracy']['ci95_low']
                      for i, condition in enumerate(conditions)]
        errors_high = [100 * summary[model_name][condition]['packet_bit_accuracy']['ci95_high'] - values[i]
                       for i, condition in enumerate(conditions)]
        axis.bar(x + (index - .5) * width, values, width, yerr=[errors_low, errors_high],
                 capsize=3, label=model_name)
    axis.set_xticks(x, conditions)
    axis.set_ylabel('Raw packet-bit accuracy (%)')
    axis.set_ylim(0, 101)
    axis.grid(axis='y', alpha=.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / 'packet_accuracy.png', dpi=180)
    plt.close(fig)
    print(output / 'report.md')


if __name__ == '__main__':
    main()
