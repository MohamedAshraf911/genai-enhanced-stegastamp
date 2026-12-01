"""Load a validation-selected strength and verify the associated model files."""

import json
import math
from pathlib import Path

from experiment_utils import sha256_file


def load_calibration(path, model_directory):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if profile.get('selected_on') != 'validation':
        raise ValueError('Calibration must be selected on validation data.')
    strength = float(profile['strength'])
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError('Calibration strength must be finite and positive.')
    verify_model_files(profile.get('model_sha256'), model_directory)
    return strength


def verify_model_files(hashes, model_directory):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Calibration is missing model checksums.')
    root = Path(model_directory).resolve()
    for name, expected in hashes.items():
        file = (root / name).resolve()
        if not file.is_relative_to(root):
            raise ValueError('Calibration contains an invalid model path.')
        if not file.is_file() or sha256_file(file) != expected:
            raise ValueError(f'Calibration belongs to different model files: {name}')
