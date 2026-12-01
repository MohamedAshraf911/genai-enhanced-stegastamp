"""Run the prepared v4 pilot, matched adaptation trials and guarded evaluation."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import read_json, run_root
from experiment_utils import sha256_file


def call(environment, script, *arguments):
    command = [str(ROOT / environment / 'Scripts/python.exe'), str(ROOT / 'scripts' / script), *map(str, arguments)]
    print('Running:', script, *arguments, flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def attacks_complete(split, qualities, pilot=False):
    for quality in qualities:
        path = run_root() / 'attacks' / f'q{quality}' / f'{split}_{"pilot" if pilot else "full"}.json'
        if not path.exists():
            return False
        for entry in read_json(path)['outputs']:
            if sha256_file(run_root() / entry['path']) != entry['sha256']:
                raise ValueError('Completed attack output checksum mismatch.')
    return True


def main():
    for split in ['train', 'validation']:
        if not attacks_complete(split, [1, 3, 5], pilot=True):
            call('.venv-attacker', 'generate_vae_attacks.py', '--split', split, '--pilot', '--qualities', 1, 3, 5)
    if not (run_root() / 'attack_selection.json').exists():
        call('.venv', 'score_decoder_attack_pilot.py')
    quality = read_json(run_root() / 'attack_selection.json')['quality']
    for split in ['train', 'validation']:
        if not attacks_complete(split, [quality]):
            call('.venv-attacker', 'generate_vae_attacks.py', '--split', split, '--qualities', quality)
    for method in ['clean_control', 'attack_adapted']:
        record_path = run_root() / method / 'run.json'
        if record_path.exists() and read_json(record_path)['status'] == 'complete':
            if not read_json(record_path).get('export_verified'):
                call('.venv', 'train_attacked_decoder.py', '--method', method, '--verify-export-only')
            continue
        call('.venv', 'train_attacked_decoder.py', '--method', method)
    if not (run_root() / 'selection.json').exists():
        call('.venv', 'evaluate_attacked_decoder.py', '--freeze-selection')
    if not attacks_complete('holdout', [1, 3, 5]):
        call('.venv-attacker', 'generate_vae_attacks.py', '--split', 'holdout', '--qualities', 1, 3, 5)
    if not (run_root() / 'holdout_results/summary.json').exists():
        call('.venv', 'evaluate_attacked_decoder.py')
    if not (run_root() / 'report/report.md').exists():
        call('.venv', 'report_decoder_attack.py')
    print('V4 pilot complete.', flush=True)


if __name__ == '__main__':
    main()
