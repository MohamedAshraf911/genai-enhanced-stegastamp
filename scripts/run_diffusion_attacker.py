"""Run the pinned upstream diffusion regeneration attacker."""

import argparse
import ast
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
os.environ['TRANSFORMERS_CACHE'] = str(ROOT / '.cache/huggingface/hub')

from decoder_attack_data import read_json
from experiment_utils import sha256_file


class CpuDtypeAdapter(ast.NodeTransformer):
    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.value, ast.Name) and node.value.id == 'torch'
                and node.attr in {'float16', 'half'}):
            return ast.copy_location(ast.Attribute(
                value=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                    attr='pipe', ctx=ast.Load()),
                attr='dtype',
                ctx=ast.Load(),
            ), node)
        return node


def load_upstream_classes(device):
    import torch
    from tqdm import tqdm

    source_dir = ROOT / '.cache/watermarkattacker'
    source_record = read_json(source_dir / 'source.json')
    for entry in source_record['files']:
        if sha256_file(source_dir / entry['file']) != entry['sha256']:
            raise ValueError('Upstream attacker source checksum mismatch.')

    module = ast.parse((source_dir / 'wmattacker.py').read_text(encoding='utf-8'))
    classes = ast.Module(
        body=[node for node in module.body
              if isinstance(node, ast.ClassDef) and node.name in {'WMAttacker', 'DiffWMAttacker'}],
        type_ignores=[],
    )
    if device == 'cpu':
        classes = CpuDtypeAdapter().visit(classes)
        ast.fix_missing_locations(classes)
    namespace = {
        'Image': __import__('PIL.Image', fromlist=['Image']),
        'np': __import__('numpy'),
        'os': os,
        'torch': torch,
        'tqdm': tqdm,
    }
    exec(compile(classes, str(source_dir / 'wmattacker.py'), 'exec'), namespace)
    return namespace, source_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--noise-step', type=int, default=60)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--model', default='stable-diffusion-v1-5/stable-diffusion-v1-5')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--seed', type=int, default=1024)
    args = parser.parse_args()

    import torch

    torch.manual_seed(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable.')
    if device == 'cpu':
        dtype = torch.float32
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    else:
        dtype = torch.float16

    inputs = [path.resolve() for path in args.input]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Input images not found: {', '.join(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / f'{path.stem}_diffusion_t{args.noise_step}.png' for path in inputs]
    if any(path.exists() for path in outputs):
        raise FileExistsError('Refusing to overwrite an existing attacker output.')

    source_dir = ROOT / '.cache/watermarkattacker'
    sys.path.insert(0, str(source_dir))
    from regen_pipe import ReSDPipeline

    namespace, _ = load_upstream_classes(device)
    pipe = ReSDPipeline.from_pretrained(args.model, torch_dtype=dtype, revision=args.revision)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    attacker = namespace['DiffWMAttacker'](pipe, batch_size=1, noise_step=args.noise_step)

    start = time.perf_counter()
    attacker.attack([str(path) for path in inputs], [str(path) for path in outputs])
    elapsed = time.perf_counter() - start
    for output in outputs:
        print(f'{output} | {sha256_file(output)}', flush=True)
    print(f'Attacked {len(outputs)} image(s) in {elapsed:.2f}s on {device}.', flush=True)


if __name__ == '__main__':
    main()
