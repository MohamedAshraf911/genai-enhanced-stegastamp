"""Encode a message using baseline, fixed, or JPEG-aware adaptive strength."""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image

from adaptive_strength import AdaptiveStrengthPolicy
from calibration import load_calibration
from experiment_utils import (IMAGE_EXTENSIONS, apply_strength, load_cover,
                              message_packet, quantize)
from model_io import WatermarkModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=str)
    parser.add_argument('--image', type=str)
    parser.add_argument('--images_dir', type=str)
    parser.add_argument('--save_dir', type=str)
    parser.add_argument('--secret', type=str, default='Stega!!')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--strength', type=float, default=None,
                         help='Residual multiplier; default 1.0 is the baseline')
    options.add_argument('--calibration', type=str,
                         help='Fixed validation-selected profile; verifies model checksums')
    options.add_argument('--adaptive-calibration', type=str,
                         help='JPEG-aware per-image strength policy; verifies model checksums')
    args = parser.parse_args()
    policy = None
    try:
        payload, secret = message_packet(args.secret)
        if args.adaptive_calibration:
            policy = AdaptiveStrengthPolicy.from_file(args.adaptive_calibration, args.model)
        elif args.calibration:
            args.strength = load_calibration(args.calibration, args.model)
        if args.strength is None:
            args.strength = 1.0
        apply_strength(np.zeros(1), np.zeros(1), args.strength)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    if args.image:
        files = [Path(args.image)]
    elif args.images_dir:
        files = sorted(Path(path) for path in glob.glob(str(Path(args.images_dir) / '*'))
                       if Path(path).suffix.lower() in IMAGE_EXTENSIONS)
    else:
        parser.error('Provide --image or --images_dir.')
    if not files:
        parser.error('No supported input images found.')
    if not args.save_dir:
        parser.error('Provide --save_dir to save encoded images.')
    output = Path(args.save_dir)
    with WatermarkModel(args.model) as model:
        output.mkdir(parents=True, exist_ok=True)
        for path in files:
            cover = load_cover(path)
            residual = model.encode_residual(cover, secret)
            strength = args.strength
            if policy is not None:
                decision = policy.select(model, cover, residual, payload, secret)
                strength = decision['strength']
                record = {'input': str(path.resolve()), 'policy': policy.metadata(), **decision}
                (output / f'{path.stem}_calibration.json').write_text(
                    json.dumps(record, indent=2) + '\n', encoding='utf-8')
            hidden = quantize(apply_strength(cover, residual, strength))
            Image.fromarray(hidden).save(output / f'{path.stem}_hidden.png')
            # Visualization only; inference always uses the raw floating residual.
            Image.fromarray(quantize(strength * residual + .5)).save(
                output / f'{path.stem}_residual.png')
            print(f'{path.name}: strength {strength}', flush=True)


if __name__ == '__main__':
    main()
