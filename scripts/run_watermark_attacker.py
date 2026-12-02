"""Run the pinned upstream VAEWMAttacker on arbitrary image files."""

import argparse
import ast
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')

from decoder_attack_data import read_json
from experiment_utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--quality', type=int, choices=range(1, 9), default=1)
    parser.add_argument('--model', default='bmshj2018-factorized')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()

    import torch
    from PIL import Image
    from torchvision import transforms
    from tqdm import tqdm
    from compressai.zoo import (bmshj2018_factorized, bmshj2018_hyperprior,
                                cheng2020_anchor, mbt2018, mbt2018_mean)

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable.')

    source_dir = ROOT / '.cache/watermarkattacker'
    source_record = read_json(source_dir / 'source.json')
    for entry in source_record['files']:
        if sha256_file(source_dir / entry['file']) != entry['sha256']:
            raise ValueError('Upstream attacker source checksum mismatch.')

    module = ast.parse((source_dir / 'wmattacker.py').read_text(encoding='utf-8'))
    classes = ast.Module(
        body=[node for node in module.body
              if isinstance(node, ast.ClassDef) and node.name in {'WMAttacker', 'VAEWMAttacker'}],
        type_ignores=[],
    )
    namespace = dict(locals())
    namespace['tqdm'] = tqdm
    exec(compile(classes, str(source_dir / 'wmattacker.py'), 'exec'), namespace)

    inputs = [path.resolve() for path in args.input]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Input images not found: {', '.join(missing)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / f'{path.stem}_vae_q{args.quality}.png' for path in inputs]
    if any(path.exists() for path in outputs):
        raise FileExistsError('Refusing to overwrite an existing attacker output.')

    start = time.perf_counter()
    attacker = namespace['VAEWMAttacker'](args.model, quality=args.quality, device=device)
    with torch.no_grad():
        attacker.attack([str(path) for path in inputs], [str(path) for path in outputs])
    elapsed = time.perf_counter() - start

    for output in outputs:
        with Image.open(output) as image:
            print(f'{output} | {image.size} | {sha256_file(output)}', flush=True)
    print(f'Attacked {len(outputs)} image(s) in {elapsed:.2f}s on {device}.', flush=True)


if __name__ == '__main__':
    main()
