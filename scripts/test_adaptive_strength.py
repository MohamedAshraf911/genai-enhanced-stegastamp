"""Evaluate the frozen adaptive policy and baseline on untouched COCO test images."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_strength import AdaptiveStrengthPolicy
from experiment_utils import sha256_file
from strength_experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path,
                        default=ROOT / 'saved_models' / 'community_ytfrdfiw')
    parser.add_argument('--manifest', type=Path,
                        default=ROOT / 'experiments' / 'coco500_split.json')
    parser.add_argument('--output', default=str(ROOT / 'experiments' / 'adaptive_strength_test_v2'))
    parser.add_argument('--limit', type=int, help='Optional first N test covers for a small attack handoff')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    config_path = ROOT / 'configs' / 'adaptive_strength_v2.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    policy = AdaptiveStrengthPolicy.from_file(config_path, args.model)
    if sha256_file(args.manifest) != config['split_manifest_sha256']:
        raise ValueError('Dataset split differs from the frozen policy.')
    options = argparse.Namespace(model=str(args.model), manifest=str(args.manifest), split='test',
                                 limit=args.limit, output=args.output, strengths=[1.0, 'adaptive'],
                                 messages=['Hello', 'Stega42', 'Image12'],
                                 jpeg_qualities=config['evaluation_jpeg_qualities'])
    run_experiment(options, strength_policy=policy)
    print('Adaptive test complete. Read:', Path(args.output) / 'summary.md')


if __name__ == '__main__':
    main()
