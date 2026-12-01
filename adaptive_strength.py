"""JPEG-aware, encode-time strength verification with an unchanged-baseline fallback."""

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from calibration import verify_model_files
from experiment_utils import apply_strength, quantize, recovery_metrics, sha256_file


def jpeg_roundtrip(image, quality):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='JPEG', quality=quality,
                                subsampling=2, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded.convert('RGB'))


class AdaptiveStrengthPolicy:
    def __init__(self, config):
        self.config = config
        candidates = config['candidate_strengths']
        if candidates != sorted(set(candidates)) or not candidates:
            raise ValueError('Candidate strengths must be distinct and increasing.')
        if any(not np.isfinite(value) or value <= 0 or value >= 1 for value in candidates):
            raise ValueError('Adaptive candidates must be positive strengths below 1.0.')
        if config['fallback_strength'] != 1.0 or config['clean_max_packet_errors'] != 0:
            raise ValueError('This policy requires an unchanged baseline fallback and exact clean bits.')
        if not isinstance(config['jpeg_max_packet_errors'], int) or not 0 <= config['jpeg_max_packet_errors'] <= 5:
            raise ValueError('JPEG error budget must be an integer within BCH correction capacity.')
        if not config['verification_jpeg_qualities'] or any(
                not isinstance(q, int) or not 1 <= q <= 100 for q in config['verification_jpeg_qualities']):
            raise ValueError('Invalid JPEG verification qualities.')

    @classmethod
    def from_file(cls, path, model_directory):
        config = json.loads(Path(path).read_text(encoding='utf-8'))
        verify_model_files(config['model_sha256'], model_directory)
        result = cls(config)
        result.config_sha256 = sha256_file(path)
        return result

    def metadata(self):
        return {'config': self.config, 'config_sha256': getattr(self, 'config_sha256', None)}

    def select(self, model, cover, residual, payload, bits):
        start = time.perf_counter()
        attempts = []
        for strength in self.config['candidate_strengths']:
            image = quantize(apply_strength(cover, residual, strength))
            clean = model.decode(image)
            clean_metrics = recovery_metrics(payload, bits, clean)
            clean_errors = int(np.count_nonzero(np.asarray(clean)[:96] != bits[:96]))
            attempt = {'strength': strength, 'clean_packet_errors': clean_errors,
                       'jpeg_checks': [], 'accepted': False}
            attempts.append(attempt)
            if clean_errors != 0 or not clean_metrics['message_success']:
                continue
            passed = True
            for quality in self.config['verification_jpeg_qualities']:
                predicted = model.decode(jpeg_roundtrip(image, quality))
                metrics = recovery_metrics(payload, bits, predicted)
                errors = int(np.count_nonzero(np.asarray(predicted)[:96] != bits[:96]))
                ok = errors <= self.config['jpeg_max_packet_errors'] and bool(metrics['message_success'])
                attempt['jpeg_checks'].append({'quality': quality, 'packet_errors': errors,
                                               'message_success': metrics['message_success']})
                if not ok:
                    passed = False
                    break
            if passed:
                attempt['accepted'] = True
                return {'strength': strength, 'fallback': False, 'attempts': attempts,
                        'verification_seconds': time.perf_counter() - start}
        return {'strength': 1.0, 'fallback': True, 'attempts': attempts,
                'verification_seconds': time.perf_counter() - start}
