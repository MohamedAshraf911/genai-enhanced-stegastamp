"""Freeze trained-model selection and evaluate the paired attacked-image holdout."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import (examples, load_config, read_json, run_root, score,
                                  verify_attacks)
from model_io import WatermarkModel
from strength_experiment import empty_destination, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-selection', action='store_true')
    args = parser.parse_args()
    config = load_config()
    if args.freeze_selection:
        target = run_root() / 'selection.json'
        if target.exists():
            raise FileExistsError('Selection already frozen.')
        methods = {name: read_json(run_root() / name / 'run.json')
                   for name in ['clean_control', 'attack_adapted']}
        if any(r['status'] != 'complete' for r in methods.values()):
            raise ValueError('Both matched trials must finish before holdout.')
        if any(not r.get('export_verified') for r in methods.values()):
            raise ValueError('Both inference exports must be checked against selected checkpoints.')
        write_json(target, {'methods': {name: {'selected_step': r['selected_step'],
            'validation': r['selected_validation'], 'saved_model': r['saved_model']} for name, r in methods.items()},
            'quality': read_json(run_root() / 'attack_selection.json')['quality'],
            'note': 'Frozen before generating or inspecting v4 attacked holdout. All three methods reported.'})
        print('Selection frozen; holdout attack generation is now permitted.')
        return
    selection = read_json(run_root() / 'selection.json')
    quality = selection['quality']
    records = examples('holdout')
    for level in config['attack']['pilot_qualities']:
        verify_attacks(records, level, 'holdout')
    output = empty_destination(run_root() / 'holdout_results')
    summaries = {}
    paths = {'original': str(ROOT / config['source_model']),
             **{name: r['saved_model'] for name, r in selection['methods'].items()}}
    for name, path in paths.items():
        with WatermarkModel(path) as model:
            rows, summaries[name] = score(model, records, quality, include_controls=True)
            for level in config['attack']['pilot_qualities']:
                if level == quality:
                    continue
                extra_rows, extra_summary = score(model, records, level)
                rows.extend(r for r in extra_rows if r['condition'] != 'clean')
                summaries[name][f'q{level}'] = extra_summary[f'q{level}']
        write_csv(output / f'{name}.csv', rows)
        print(name, summaries[name], flush=True)
    write_json(output / 'summary.json', summaries)


if __name__ == '__main__':
    main()
