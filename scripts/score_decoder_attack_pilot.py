"""Measure attack difficulty and freeze an attack setting using training covers only."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import (attack_path, decoder_pixels, examples, load_config,
                                  run_root, score, verify_clean)
from experiment_utils import quality_metrics
from model_io import WatermarkModel
from strength_experiment import empty_destination, write_csv, write_json


def main():
    config = load_config()
    output = empty_destination(run_root() / 'pilot')
    results = {}
    with WatermarkModel(ROOT / config['source_model']) as model:
        for split in ['train', 'validation']:
            records = examples(split, pilot=True)
            for quality in config['attack']['pilot_qualities']:
                rows, summary = score(model, records, quality, include_controls=True)
                metrics = [quality_metrics(decoder_pixels(verify_clean(r)), decoder_pixels(attack_path(r, quality)))
                           for r in records]
                summary['attack_quality_vs_watermarked'] = {
                    key: float(np.mean([m[key] for m in metrics])) for key in ['psnr_db', 'ssim']}
                results[f'{split}_q{quality}'] = summary
                write_csv(output / f'{split}_q{quality}.csv', rows)
                print(split, quality, summary, flush=True)
    # The closest training accuracy to 95% is a bounded pilot heuristic,
    # not a selected final performance result. Validation does not choose severity.
    quality = min(config['attack']['pilot_qualities'], key=lambda q:
        abs(results[f'train_q{q}'][f'q{q}']['packet_bit_accuracy'] - .95))
    selected = {'quality': quality, 'rule': 'Closest training raw packet accuracy to 95%; training covers only',
                'pilot_results': results, 'diffusion_tested': False}
    write_json(run_root() / 'attack_selection.json', selected)
    write_json(output / 'summary.json', results)
    print('Frozen attack setting:', quality, flush=True)


if __name__ == '__main__':
    main()
