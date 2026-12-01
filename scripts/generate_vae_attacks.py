"""Run the unchanged upstream VAEWMAttacker on checksummed cached PNGs.

The class is selected from the cached source via AST to avoid importing unrelated
BM3D/OpenCV/matplotlib attack dependencies. Its class body is not modified.
"""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['TORCH_HOME'] = str(ROOT / '.cache/torch')
from decoder_attack_data import attack_path, examples, load_config, read_json, run_root, verify_clean
from experiment_utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['train', 'validation', 'holdout'], required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--qualities', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if args.split == 'holdout' and not (run_root() / 'selection.json').is_file():
        parser.error('Freeze decoder checkpoint selection before opening attack holdout.')
    import torch
    from PIL import Image
    from torchvision import transforms
    from tqdm import tqdm
    from compressai.zoo import bmshj2018_factorized, bmshj2018_hyperprior, mbt2018_mean, mbt2018, cheng2020_anchor

    source_dir = ROOT / '.cache/watermarkattacker'
    source_record = read_json(source_dir / 'source.json')
    for file in source_record['files']:
        if sha256_file(source_dir / file['file']) != file['sha256']:
            raise ValueError('Upstream attacker source checksum mismatch.')
    module = ast.parse((source_dir / 'wmattacker.py').read_text())
    classes = ast.Module(body=[node for node in module.body if isinstance(node, ast.ClassDef)
                               and node.name in ['WMAttacker', 'VAEWMAttacker']], type_ignores=[])
    namespace = dict(locals())
    # Keep numerical behavior unchanged; emit one timing line rather than per-image UI bars.
    namespace['tqdm'] = lambda iterator: iterator
    exec(compile(classes, str(source_dir / 'wmattacker.py'), 'exec'), namespace)
    config = load_config()
    device = config['attack']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Configured CUDA is unavailable; benchmark before opting into CPU.')
    torch.set_num_threads(4)
    records = examples(args.split, args.pilot)
    for quality in args.qualities:
        paths = [verify_clean(record) for record in records]
        outputs = [attack_path(record, quality) for record in records]
        output_dir = outputs[0].parent
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = output_dir / f'{args.split}_{"pilot" if args.pilot else "full"}.json'
        if metadata.exists():
            existing = read_json(metadata)
            for entry in existing['outputs']:
                if sha256_file(run_root() / entry['path']) != entry['sha256']:
                    raise ValueError('Existing attack output checksum mismatch.')
            print(f'Already complete: {metadata}', flush=True)
            continue
        # Reuse exact pilot outputs; never regenerate them silently.
        pending = [(p, o) for p, o in zip(paths, outputs) if not o.exists()]
        start = time.perf_counter()
        attacker = namespace['VAEWMAttacker'](config['attack']['model'], quality=quality,
                                             metric=config['attack']['metric'], device=device)
        with torch.no_grad():
            if pending:
                attacker.attack([str(p) for p, _ in pending], [str(o) for _, o in pending])
        elapsed = time.perf_counter() - start
        weights = {p.name: sha256_file(p) for p in (ROOT / '.cache/torch/hub/checkpoints').glob('*') if p.is_file()}
        data = {'family': 'Regen-VAE', 'quality': quality, 'model': config['attack']['model'],
            'upstream_source': source_record, 'torch': torch.__version__, 'device': device,
            'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
            'seconds_including_model_load': elapsed, 'generated_count': len(pending),
            'weight_sha256': weights,
            'outputs': [{'id': r['id'], 'path': p.relative_to(run_root()).as_posix(),
                         'sha256': sha256_file(p)} for r, p in zip(records, outputs)]}
        metadata.write_text(json.dumps(data, indent=2)+'\n')
        print(f'{args.split}: q{quality}, {len(pending)} generated in {elapsed:.1f}s', flush=True)
        del attacker
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
